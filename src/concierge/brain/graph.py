"""The concierge LangGraph graph — the portable reasoning brain.

Shape:

    trim (bounds the history — entry only, once per turn)
      │
      ▼
    agent ──(no tool calls)────────────────────────────────────────────► END
      │
      └─(tool calls)─► gate ──(reads run here; ≤1 write is held, unanswered)─┐
                          (calendar item writes run here too, never held)    │
                          no write held ─────────────────────────────────────┴─► agent
                          a write held  ─► interrupt(summary)
                                              │
                        user says yes ────────┼─► commit ─► agent
                        user says no  ────────┼─► release ─► agent
                        asks for another ─────┼─► release ─► agent (their words are their turn)
                        unclear ───────────────► interrupt again (loops in place)

**``gate`` answers every ``tool_call_id`` from the model's turn in one pass** — reads run inline and
at most one write proposal is held; any additional write in the same batch is refused with a
same-turn recovery message rather than silently dropped (the Converse API requires a result for
every ``toolUse``, so leaving one unanswered breaks the whole thread on the model's next call). The
held write's OWN ``tool_call_id`` is deliberately left unanswered by ``gate`` — ``confirm`` is its
sole answerer, once, with whatever the user's decision turns out to be. Answering it twice (once as
"held" in ``gate``, again as "committed"/"released" in ``confirm``) is what real Bedrock rejects:
the Converse API allows exactly one ``toolResult`` per ``toolUse``, and ``ChatBedrockConverse``
merges consecutive ``ToolMessage``s into a single turn, so a duplicate answer surfaces as a
``ValidationException`` on the very next model call — i.e. right after a successful commit.

**A malformed call is answered, never run and never fatal** (#283). Before anything runs, ``gate``
checks each call against its tool's own argument schema; a call that names no tool, or whose
arguments do not fit (a required one missing, a wrong type), is answered once on its own
``tool_call_id`` with an error saying which field, and the model can fix it in the same turn. Such
a call is not held, so ``confirm`` never sees it. Raised instead, it ended the whole turn and the
model, never told why, made the same call again (dev call ``457dffc3``). A call whose arguments are
not valid JSON at all sits in ``AIMessage.invalid_tool_calls``, not ``tool_calls``, but still goes
back to the provider as one of the assistant's calls: ``route`` sends such a step to ``gate`` too,
and ``gate`` answers each one the same way, on its own id.

**The gate is the enforcement of always-confirm (D1.8/INV-005), not the prompt.** Two properties
make an unconfirmed write structurally impossible rather than merely discouraged:

1. The model's catalog contains no tool that commits. It can only ever call ``hold_*``, which
   proposes and returns a summary (ADR-0008 two-phase, soft hold).
2. The commit is performed inside the ``confirm`` node — reachable only through an ``interrupt``
   that the user's explicit yes resumed. Deleting the confirm text from the prompt changes nothing.

**An unclear answer loops the interrupt inside ``confirm`` rather than returning to ``agent``.**
That keeps exactly one interrupt live for as long as the hold is open: the client always has
something to resume, and ``pending_confirmation`` can never go stale. The unclear text is folded
into the next interrupt payload, and a side model call answers any question in it ("how much is it
again?") before re-asking for yes/no — see the ``confirm`` node's NOTE for how that side call is
kept out of the durable history, and its attempt cap.

**A re-statement loops the interrupt too, and is counted, not judged.** When the API re-states the
question over a barge-in instead of reading the caller's words, it resumes the gate with
``GATE_RESTATED``; ``confirm`` asks the same action again and counts it in the interrupt
(``RESTATES_KEY``), so the API can re-state each hold's question over a barge-in once. It is never
an unclear answer, never reaches the side model, and never commits or releases anything.

**An answer that asks for something else ends the gate at once** ("actually, make it Tuesday
instead"; ``carries_new_request``). It is neither consent nor a question about the hold, so the
hold is released and the caller's own words join the history as their turn: ``agent`` acts on them
straight away, and the caller never has to say Tuesday twice. This is checked before a yes is
committed, so "yes, book it for Tuesday" said to a Saturday proposal books nothing.

**A write to the caller's own calendar item is the one write that is not held** (Constitution P5's
calendar exemption, ADR-0008 addendum 2026-11-06). ``CALENDAR_WRITE_TOOLS`` are not in
``SIDE_EFFECTING_TOOLS`` and are not ``hold_*`` tools: ``gate`` runs them inline, one at a time in
the order asked (never gathered with the reads), with no ``interrupt`` and no ``confirm``, and
answers each ``tool_call_id`` exactly once with the report-back the reply is written from. A
calendar write with no verified caller fails closed and is still answered. At most five run per
caller turn, counted across its agent passes: a step asking for more than five sends none and asks
the caller to split the request, and a write beyond the fifth is refused unsent — each still
answered once. Booking writes are untouched by this path.

**A schedule clash is spoken once per call and shown as a card** (owner decision 2026-12-12,
golden CL-05; ``brain/clashes.py``). A hold that meets a clash (a busy calendar event over the
slot, a drive too tight to the next booking) carries each as a note, built in code from the
schedule check, whose spoken sentence leads the backend's readback. ``gate`` leaves a sentence out
of the readback when the call already said that clash: an earlier readback carried it, or the
agent's own words named the calendar event after a check reported it. A clash's card rides the
interrupt (``clash_cards``) the first time it is shown; the API sends it. What was said and shown is
recorded on the hold's tool answer (``response_metadata``, hashed marks; ``confirm`` stamps it), not
in graph state. Decided once per hold in ``gate``, which is never replayed; the readback is still
the question the caller says yes to, and nothing about the yes changes.

**Each caller turn starts on the fast model tier; a text turn still going after two agent passes
finishes on the deep tier** (``_turn_tier``). Both tiers get the same tools, the same nodes and the
same gate: the tier changes which model answers, never what it may do. A voice turn stays on fast.

**With ``model_decides`` on (#286, ADR-0008 addendum 2026-12-02) the model judges the answer and
code checks the judgement.** ``confirm`` asks the deep tier for a structured verdict on the one
live hold (``brain/consent.py``) instead of ``classify_confirmation`` and ``carries_new_request``,
and commits only on a ``yes`` for that hold whose quote is in the caller's own words this turn,
with no stop word in them, from the deep tier rather than its timeout fallback. A question is
answered with read tools while the hold stays open; a change or a no releases it; the unclear cap
stays. Each run of ``confirm`` judges ONE answer and, unless it resolves the gate, returns with the
outcome on the hold and re-enters itself, so a resume never re-judges an earlier answer (the model
call is not a pure function of the answer, the way the word lists are). Taps, reports, a session
that ended and a question never heard are read as before. The structure above is unchanged: no
commit tool in any catalog, the commit only here, after an interrupt. Of the caller-pick checks in
``gate`` only two stay on under the flag: a held time must be one a tool returned, and the owner's
usual-first rule (2026-12-12, G-D32): no hold or waitlist join from history alone on the caller's
first mention of their usual (``caller_pick.usual_first_unconfirmed``). That rule is the owner's,
not a reading of which option the caller meant, so the flag does not turn it off.

Voice reuses this untouched: a spoken "yes" arrives as the resume value and is classified here
(``classify_confirmation``), so the voice stage never decides what "yes" means (ADR-0012). The API
layer (``api/__init__.py``) is responsible for detecting a live interrupt on the thread and routing
*any* incoming turn — typed, spoken, or tapped — to resume it rather than starting a fresh turn.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ValidationError

from concierge.brain import clashes, consent
from concierge.brain.caller_memory import Usual, memory_card, usual_choice
from concierge.brain.caller_pick import (
    FIXED_REPLY_MARK,
    OPTIONS_INSTEAD_MARK,
    history_usual,
    options_instead,
    refusal_for_hold,
    refusal_question,
    refused_this_turn,
    repeats_refused_proposal,
    time_not_offered_refusal,
    unpicked_fields,
    usual_first_unconfirmed,
    usual_offer_accepted,
)
from concierge.brain.context import answer_unanswered_tool_calls, select_history
from concierge.brain.grounding import correction_note, ungrounded_claims
from concierge.brain.screen_claim import CARD_FOR_REPLY_MARK, card_for_reply
from concierge.brain.skills import turn_groups
from concierge.brain.spoken import (
    ONE_QUESTION_EXTRA,
    ONE_QUESTION_NOTE,
    PROSE_ASK_MARK,
    PROSE_ASK_NOTE,
    SHORTEN_MARK,
    SHORTEN_NOTE,
    SHORTEN_REPORT_NOTE,
    SPOKEN_MARK,
    SPOKEN_WORD_LIMIT,
    asks_to_book_in_prose,
    known_names,
    known_venues,
    one_draft,
    one_question,
    questions_in,
    reply_text,
    rewrite_refused,
    shorter_reply_kept,
    spoken_reply,
    trim_spoken,
)
from concierge.brain.state import ConciergeState, PendingConfirmation
from concierge.config import (
    INITIATOR_CONFIG_KEY,
    LOCATION_CONFIG_KEY,
    MODALITY_CONFIG_KEY,
    MODEL_TIER_METADATA_KEY,
    SUGGESTION_CONFIG_KEY,
    SUGGESTION_EVIDENCE_CONFIG_KEY,
    TIMEZONE_CONFIG_KEY,
    Initiator,
    ModelTier,
    get_settings,
)
from concierge.tools import preferences as stated_preferences
from concierge.tools.backend import (
    BackendError,
    BookingBackend,
    CommitOutcomeUnknown,
    HoldExpired,
    PrepaymentRequired,
)
from concierge.tools.backend import _spoken_datetime as spoken_datetime
from concierge.tools.backend import _spoken_number as spoken_number
from concierge.tools.backend import _spoken_ordinal as spoken_ordinal
from concierge.tools.backend import _waitlist_window as waitlist_window
from concierge.tools.conflicts import same_clock, usable_zone, zone_place
from concierge.tools.contracts import DataConsentKind, Hold, HoldAction, WaitlistEntry
from concierge.tools.prepaid import (
    APPROVAL_OPEN_KEY,
    APPROVAL_REQUEST_KEY,
    PAYMENT_OUTCOME_MARK,
    ApprovalReport,
    approval_facts,
    approval_report_of,
    approval_request_sentence,
    hold_lapsed_sentence,
    is_approval_report_shaped,
    is_payment_report_shaped,
    keeps_hold_open,
    known_prepaid,
    not_approved_sentence,
    not_paid_retry_sentence,
    not_paid_sentence,
    paid_sentence,
    payment_report_of,
)
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable

    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.graph.state import CompiledStateGraph

    # (tier, tools) -> a runnable chat model. Injectable so tests can script the model.
    ModelFactory = Callable[[ModelTier, list[Any]], Any]

# Words that resume a paused write. Deliberately conservative: anything unrecognised is treated as
# "not a yes" and handed back to the model to ask again — the failure mode of a missed yes is a
# re-ask, the failure mode of a false yes is an unwanted booking.
_AFFIRMATIVE = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "yup",
        "sure",
        "ok",
        "okay",
        "confirm",
        "confirmed",
        "do it",
        "go ahead",
        "book it",
        "please do",
        "that's right",
        "correct",
        "sounds good",
        "perfect",
        # CASUAL YESES (golden run 2026-12-11, CF-06): "Yep, go for it." was said three times out
        # of three to a readback and re-asked every time. Each is an instruction to go ahead, as
        # "do it" and "book it" are; a three-word one is read as a lead like the two-word ones.
        "go for it",
        "lock it in",
        "yes please",
        # Agreement that OPENS an answer as readily as "yes" does. "That's fine, that's fine." was
        # spoken at the gate on 2026-10-09 and re-asked, because "that's" alone opens nothing.
        # The no-apostrophe forms are what STT emits when it drops the mark; curly ones are folded
        # to straight before matching. Never a hedge ("I guess", "maybe") — those are not consent.
        "fine",
        "that's fine",
        "thats fine",
        "that's great",
        "thats great",
        "that's perfect",
        "thats perfect",
    }
)
# Words allowed to FOLLOW a leading affirmative in a TERSE answer without changing what is being
# agreed to ("yes please, book it", "yeah, that'd be great"). Anything outside this set means the
# utterance carries substance beyond consent — "yeah, Tuesday instead", "yes but at ten" — and must
# NOT commit the held action.
#
# This matters most under barge-in: "yeah"/"sure" are extremely common as backchannels spoken over
# the agent's restatement, and the interrupted turn's transcript is what resumes the gate. Without
# this check a backchannel that happens to start with an affirmative books whatever was held, even
# though the rest of the sentence was asking for something different.
#
# The set was written for that case and then never consulted: until 2026-10-09 the terse branch of
# ``classify_confirmation`` read ANY short answer with an affirmative lead as YES, so "Yeah, Tuesday
# instead" committed the ORIGINAL hold. Every word here must be unable to name a different day,
# time, person, place or service on its own or in combination with the others — a word that could
# is left out, and the answer it appears in is re-asked rather than guessed at.
_AFFIRMATIVE_TAIL = frozenset(
    {
        "absolutely",
        "ahead",
        "all",
        "alright",
        "awesome",
        "be",
        "book",
        "brilliant",
        "cheers",
        "confirm",
        "confirmed",
        "cool",
        "correct",
        "course",
        "definitely",
        "do",
        "exactly",
        "excellent",
        "fine",
        # "for" and "lock": "yep, go for it", "yeah, lock it in" (CF-06). Neither names a day, a
        # time, a person or a place; "yes for Tuesday" still fails on "Tuesday".
        "for",
        "go",
        "good",
        "great",
        "in",
        "it",
        "it's",
        "its",
        "lock",
        "lovely",
        "me",
        "much",
        "of",
        "ok",
        "okay",
        "perfect",
        "please",
        "right",
        "so",
        "sounds",
        "sure",
        "thank",
        "thanks",
        "that",
        "that'd",
        "that'll",
        "that's",
        "thatd",
        "thats",
        "thing",
        "works",
        "yeah",
        "yep",
        "yes",
        "you",
        "yup",
    }
)
# Hesitation sounds STT transcribes mid-answer ("yes, uh, book it"). Allowed BETWEEN the words of a
# terse yes, never as its LAST word: an answer that trails off on "um" is a caller still deciding,
# and the end of turn may have cut off exactly the part that changes what gets written. "hmm" and
# "mm" are deliberately absent — they are doubt, not a pause.
_DISFLUENCIES = frozenset({"uh", "uhh", "um", "umm", "er", "erm", "ah", "ahh"})
# Apostrophe look-alikes folded to U+0027 before matching: right and left single quotation marks,
# the reversed-9 quotation mark, the modifier-letter apostrophe, prime, grave and acute accents,
# and the fullwidth apostrophe. Any of them inside "don't" hides the word from every list here.
_APOSTROPHES = str.maketrans(dict.fromkeys("’‘‛ʼ′`´＇", "'"))
_NEGATIVE = frozenset(
    {
        "no",
        "nope",
        "nah",
        "cancel",
        "stop",
        "don't",
        "do not",
        "wait",
        "hold on",
        "never mind",
        "nevermind",
        "not now",
        "changed my mind",
    }
)


# Speech disfluencies that STT faithfully transcribes and that carry no meaning. They are stripped
# from the FRONT of an answer before classification: on 2026-08-21 a caller said "Uh, yes, book it."
# four times and every one classified as UNCLEAR, because "uh" occupied the only slot the matcher
# looked at. Nothing was ever booked, and the gate looped until the call was hung up.
#
# Stripping these only ever REVEALS the first meaningful word — it never widens the match to a
# yes/no buried mid-sentence, so "no, yes I mean tomorrow" still classifies as NO.
_FILLERS = frozenset(
    {
        "uh",
        "uhh",
        "um",
        "umm",
        "ah",
        "ahh",
        "er",
        "erm",
        "hmm",
        "mm",
        "mmm",
        "well",
        "so",
        "like",
        "right",
        "okay so",
        "ok so",
        "actually",
        "yeah so",
        "well so",
    }
)


_TERSE_ANSWER_WORDS = 4
"""How many meaningful words an utterance may have and still be read as a bare yes/no.

Four covers the way people actually answer a gate — "yes", "yeah go ahead", "uh, yes, book it",
"yes that's right" — while excluding the sentences that got a caller booked without consent on
2026-08-25. It is a heuristic and is meant to be: past this length the classifier stops guessing
and asks again, which is always safe, rather than reading intent it cannot see.
"""

_EXPLICIT_CONSENT = frozenset(
    {
        "yes please",
        "yes do it",
        "yes go ahead",
        "yes book it",
        "yes that's right",
        "yes thats right",
        "go ahead",
        "go ahead and book it",
        "do it",
        "book it",
        "please book it",
        "please do it",
        "book that",
        "confirm it",
        "confirm that",
        "please confirm",
        "that's confirmed",
        "sounds good book it",
        "go for it",
        "lock it in",
        # TRUNCATIONS. Speech recognition drops the trailing word of a short command far more
        # often than a middle one, so the instruction "yes, book it" reaches this function as
        # "yes, book" — and on the 2026-08-25 call it did exactly that, as
        # "They ask like that. Yes, book". Six meaningful words puts it past the length rule, no
        # phrase below matched, and the caller's third attempt at saying yes was classified
        # UNCLEAR. Each of these is still an instruction to ACT rather than agreement (the test
        # the set above is built on): a bare "book" or "do" is a verb in the imperative, which is
        # why the verb alone is not enough and a lead-in word is required.
        "yes book",
        "yeah book",
        "just book",
        "just book it",
        "go ahead book",
        "yes confirm",
        "just confirm",
    }
)
"""Phrases that authorise the pending action inside a LONGER utterance.

Every one of these is an instruction to act, not merely agreement with what was said. That is the
distinction the length rule above cannot make on its own: "yeah, that's the one I meant" agrees,
"yeah, book it" authorises, and only the second may commit a write.

Matched as a whole-word run anywhere in the answer, but only after ``_NEGATION_WORDS`` has ruled
the utterance out — so "don't book it" and "no, book it tomorrow instead" never reach here.
"""

_NEGATION_WORDS = frozenset(
    {
        "not",
        "don't",
        "dont",
        "doesn't",
        "doesnt",
        "won't",
        "wont",
        "can't",
        "cant",
        "never",
        "no",
        "nope",
        "instead",
        "rather",
        "wait",
        "hold",
        "stop",
        "cancel",
        "before",
        "unless",
        "but",
        # CONDITIONALS. Found on 2026-08-25 while regression-testing the call above: "yes, book it
        # after you check the price first" committed, because "after" is not "but". It is the same
        # shape as "before"/"unless" already here — a yes with a condition attached to it — and the
        # condition is precisely the part that still needs answering. Once one was missing the rest
        # were too: "if", "once", "when", "though", "except" and "while" all read as consent.
        #
        # Note what is deliberately NOT here: "and" ("yes, book it and send me the details") and
        # "please" ("yes, book it please") extend a yes rather than qualifying it, and adding them
        # would refuse ordinary consent. The test is whether the clause could change what gets
        # written — "after you check the price" could; "and send me the details" could not.
        "after",
        "once",
        "when",
        "if",
        "though",
        "although",
        "except",
        "while",
        "provided",
        "assuming",
    }
)
"""Words that disqualify a long utterance from being read as consent.

Not a negation parser — a tripwire. This function cannot tell what "not" attaches to, and a gate
answer is the wrong place to find out: "yes, but not at that price" and "yes, book it" differ by
one clause and by everything. Anything carrying one of these goes back to the user as UNCLEAR.

"but", "instead", "rather", "before" and "unless" are here for the same reason though they negate
nothing themselves — each introduces a qualification, and a qualified yes is not a yes yet.
"""

# THE CANCEL GATE. Every list above was written for "Shall I book…?", where "cancel" can only mean
# "drop this", so it is a no-word and a disqualifier. Asked "Shall I cancel your haircut on
# Friday?", the same word is the action read back: "Cancel it" was a NO (the hold released, the
# caller told "the booking was not cancelled"), "Yes, cancel it" was UNCLEAR and was re-asked until
# the cap released it, and no long answer could ever consent. The most natural spoken yes to a
# cancellation could not cancel anything.
#
# So at a cancel readback only, "cancel" stops declining and joins the words that agree. Every
# other no-word still decides ("no", "don't cancel", "stop", "wait"), and "keep it" / "leave it" —
# a no only here — join them. The tail gains only words that cannot name a different booking
# ("the", "booking", "appointment"); "cancel the Tuesday one" still reaches ``carries_new_request``,
# which releases the hold and hands the words on. Book, move and waitlist gates are unchanged.
_CANCEL_AFFIRMATIVE = _AFFIRMATIVE | {"cancel", "cancel it", "cancel that"}
_CANCEL_AFFIRMATIVE_TAIL = _AFFIRMATIVE_TAIL | {"cancel", "the", "booking", "appointment"}
_CANCEL_NEGATIVE = (_NEGATIVE - {"cancel"}) | {"keep it", "leave it"}
_CANCEL_EXPLICIT_CONSENT = _EXPLICIT_CONSENT | {
    "cancel it",
    "cancel that",
    "please cancel",
    "please cancel it",
    "go ahead and cancel",
    "go ahead and cancel it",
    "yes cancel",
    "yes cancel it",
    "just cancel it",
}
_CANCEL_NEGATION_WORDS = _NEGATION_WORDS - {"cancel"}


class Confirmation(StrEnum):
    """How the user answered the gate."""

    YES = "yes"
    NO = "no"
    UNCLEAR = "unclear"


def classify_confirmation(answer: Any, action: str | None = None) -> Confirmation:
    """Classify a gate answer from either modality (FR-065). See :func:`classify_with_reason`."""
    return classify_with_reason(answer, action)[0]


def is_explicit_consent(answer: Any, action: str | None = None) -> bool:
    """Whether words are a YES that also say to act ("yes, go ahead and book it", "book it").

    A bare "yes" or "yeah" may be agreeing with the question before, so a barge-in still re-states
    over one; an instruction to act is consent to the question on screen (2026-11-30 dev calls).
    """
    if not isinstance(answer, str) or classify_confirmation(answer, action) is not Confirmation.YES:
        return False
    phrases = _CANCEL_EXPLICIT_CONSENT if action == HoldAction.CANCEL else _EXPLICIT_CONSENT
    normalized = answer.translate(_APOSTROPHES).lower()
    for mark in ",.!?":
        normalized = normalized.replace(mark, " ")
    haystack = f" {' '.join(normalized.split())} "
    return any(f" {phrase} " in haystack for phrase in phrases)


def _wrote_since_caller(messages: Sequence[Any]) -> bool:
    """Whether a hold or a commit was answered since the caller's latest turn: the reply then
    reads back or reports a write, and the length net keeps every sentence that may report it."""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return False
        if isinstance(message, ToolMessage) and (
            str(message.name or "").startswith("hold_") or message.name == "confirm_hold"
        ):
            return True
    return False


def _spoken(content: Any, messages: Sequence[Any], limit: int = SPOKEN_WORD_LIMIT) -> str:
    """A reply's words as they are said, with ``spoken_replies_enabled`` on: one draft
    (``reply_text``, ``one_draft``), no markdown or list (``spoken_reply``), and within the length
    net (``trim_spoken``) with the names the thread's tool results gave as facts. Code, no model
    call. Never given a readback: the gate's summary is the backend's own words and never comes
    through here. ``limit`` is the words the reply may take: fewer than 30 when a line is added
    after it in code (the waitlist next step)."""
    said = spoken_reply(one_draft(reply_text(content)))
    return trim_spoken(
        said, limit, names=known_names(messages), wrote=_wrote_since_caller(messages)
    )


def is_plain_yes(answer: Any) -> bool:
    """Whether words are a short yes and nothing else ("yes", "yeah, that's perfect"): every word
    after the lead agrees. A long answer that merely contains a consent phrase is not one, since
    it has room to name something else ("yes please, the Paddington one, go ahead")."""
    return classify_with_reason(answer) in {
        (Confirmation.YES, "affirmative"),
        (Confirmation.YES, "affirmative_lead"),
    }


def classify_with_reason(answer: Any, action: str | None = None) -> tuple[Confirmation, str]:
    """Classify a gate answer from either modality (FR-065), and name the rule that decided it.

    The reason is an enum-shaped word for the call flow's ``gate_verdict`` (2026-11-27: a spoken
    answer was judged unclear and nothing said why). It names a branch below, never the words.

    Text taps send a structured ``{"confirmed": bool}``; text chat and voice send words. Structured
    input wins because it is unambiguous; free text is matched conservatively and anything else is
    ``UNCLEAR`` so the model re-asks rather than guessing.

    ``action`` is the held ``HoldAction``. Only a cancel changes the reading — "cancel it" agrees
    with "Shall I cancel…?" (the cancel-gate lists above); any other action, or none, reads as
    every gate did before.
    """
    cancelling = action == HoldAction.CANCEL
    affirmative = _CANCEL_AFFIRMATIVE if cancelling else _AFFIRMATIVE
    affirmative_tail = _CANCEL_AFFIRMATIVE_TAIL if cancelling else _AFFIRMATIVE_TAIL
    negative = _CANCEL_NEGATIVE if cancelling else _NEGATIVE
    explicit_consent = _CANCEL_EXPLICIT_CONSENT if cancelling else _EXPLICIT_CONSENT
    negation_words = _CANCEL_NEGATION_WORDS if cancelling else _NEGATION_WORDS

    if isinstance(answer, dict):
        confirmed = answer.get("confirmed")
        if isinstance(confirmed, bool):
            return (Confirmation.YES if confirmed else Confirmation.NO), "tap"
        answer = answer.get("text", "")

    if not isinstance(answer, str):
        return Confirmation.UNCLEAR, "not_text"

    # Fold every apostrophe-like mark to a straight one BEFORE anything is matched. Every word list
    # in this module spells "don't" and "that's" with U+0027, and the transcription model can emit
    # U+2019 instead. Unfolded, "Yes please, don’t book it yet" slipped past _NEGATION_WORDS and
    # committed on "book it", and "Yeah, that’d be great." missed the tail and was re-asked.
    normalized = answer.translate(_APOSTROPHES).strip().lower().rstrip(".!")
    if not normalized:
        return Confirmation.UNCLEAR, "empty"
    if normalized in affirmative:
        return Confirmation.YES, "affirmative"
    if normalized in negative:
        return Confirmation.NO, "negative"

    # Split on sentence punctuation as well as commas. A spoken answer arrives as one transcript
    # ("Stop. Stop it."), so the decisive word is often followed by a full stop rather than a
    # comma — splitting only on commas left "stop." unmatched.
    tokens = normalized.replace(",", " ").replace(".", " ").replace("!", " ").replace("?", " ")
    words = tokens.split()

    # Drop leading fillers so the FIRST MEANINGFUL word is the one classified. Two-word fillers
    # ("okay so") are checked before single words, since "okay" alone is itself an affirmative and
    # would otherwise swallow the "so" and match early.
    index = 0
    while index < len(words):
        pair = " ".join(words[index : index + 2])
        if pair in _FILLERS:
            index += 2
            continue
        if words[index] in _FILLERS:
            index += 1
            continue
        break
    meaningful = words[index:]

    if not meaningful:
        return Confirmation.UNCLEAR, "filler_only"

    # A NEGATIVE lead always decides, at any length. Declining is safe to over-detect: the worst
    # case is a released hold and a re-ask, whereas the worst case of a missed "no" is a booking
    # the user tried to stop. The asymmetry is deliberate and runs the same way as the length rule
    # below — both fail towards "nothing was written".
    if meaningful[0] in negative or " ".join(meaningful[:2]) in negative:
        return Confirmation.NO, "negative_lead"

    # An AFFIRMATIVE lead decides only in a SHORT answer.
    #
    # On 2026-08-25 a caller was asked "shall I go ahead?" and replied, at length, that the
    # assistant should be explicit about what it was doing before adding anything — a criticism of
    # its behaviour, opening with the word "Yeah". The first meaningful word was "yeah", so this
    # returned YES and the waitlist join committed. The caller had not consented to anything; they
    # were telling it to stop assuming consent. Same shape commits a booking, a reschedule or a
    # cancellation — every ``hold_*`` action resumes through this one function.
    #
    # "The first meaningful word decides" was itself a fix, for a real 2026-08-21 incident (see
    # _FILLERS) where "Uh, yes, book it." classified as UNCLEAR four times and nothing was ever
    # booked. That fix was right for the answers it was written for — SHORT ones — and wrong when
    # generalised to sentences, because a sentence beginning "yeah" is usually agreeing with the
    # conversation, not authorising a write.
    #
    # So length decides which reading applies. Up to _TERSE_ANSWER_WORDS meaningful words the
    # answer is an answer, and a leading affirmative is consent ("yes", "yeah go ahead", "uh, yes,
    # book it"). Beyond that the utterance is doing something else — asking, correcting,
    # instructing — and consent must be explicit rather than inferred from how it happens to open.
    #
    # Even a terse answer is consent only when NOTHING after its lead says anything else. Four
    # words is room enough to change course — "Yeah, Tuesday instead", "Yes but at ten", "Sure,
    # wait" — and until 2026-10-09 each of those committed the ORIGINAL hold, because the lead was
    # all this branch read. So every word after the lead must be agreement (_AFFIRMATIVE_TAIL) or a
    # mid-answer hesitation (_DISFLUENCIES). Anything else is UNCLEAR, never NO: nothing the caller
    # said declined, so the hold stays open and the gate asks again.
    lead = next(
        (n for n in (3, 2, 1) if len(meaningful) >= n and " ".join(meaningful[:n]) in affirmative),
        0,
    )
    if len(meaningful) <= _TERSE_ANSWER_WORDS:
        tail = meaningful[lead:]
        agrees = all(word in affirmative_tail or word in _DISFLUENCIES for word in tail)
        trails_off = bool(tail) and tail[-1] in _DISFLUENCIES
        if not lead:
            return Confirmation.UNCLEAR, "no_affirmative_lead"
        if not agrees:
            return Confirmation.UNCLEAR, "qualified_tail"
        if trails_off:
            return Confirmation.UNCLEAR, "trails_off"
        return Confirmation.YES, "affirmative_lead"

    # A long utterance: consent only on an unambiguous commit phrase somewhere in it ("yes please
    # go ahead", "book it then"). Matched as whole-word runs so "don't book it" cannot match —
    # a negation anywhere in a long answer disqualifies it outright, since this function cannot
    # parse what the negation attaches to and must not guess.
    if any(negation in meaningful for negation in negation_words):
        return Confirmation.UNCLEAR, "long_with_negation"
    haystack = " ".join(meaningful)
    if any(f" {phrase} " in f" {haystack} " for phrase in explicit_consent):
        return Confirmation.YES, "explicit_consent"

    # Anything else stays UNCLEAR, which re-asks and leaves the hold pending. The hold is not
    # released and nothing is written, so the cost of being wrong here is one extra question —
    # against the cost of a wrong YES, which is an action the user never authorised.
    return Confirmation.UNCLEAR, "long_no_consent"


# Phrases that assert an action ALREADY happened. Matched against a side reply, which is spoken
# while the hold is still pending — so any of these would be a false statement to the caller.
# Deliberately matched on completed-state wording ("is booked", "that's confirmed") rather than on
# the bare words "book" or "confirm", which appear in perfectly correct pending-state sentences
# such as "shall I book that?" or "please confirm yes or no".
_COMPLETION_CLAIMS = (
    "is booked",
    "is confirmed",
    "are booked",
    "are confirmed",
    "has been booked",
    "have been booked",
    "has been confirmed",
    "have been confirmed",
    "that's confirmed",
    "thats confirmed",
    "that is confirmed",
    "that's booked",
    "thats booked",
    "that is booked",
    "you're booked",
    "youre booked",
    "you are booked",
    "is set for",
    "is all set",
    "you're all set",
    "youre all set",
    "i've booked",
    "ive booked",
    "i have booked",
    "i've confirmed",
    "ive confirmed",
    "i have confirmed",
    "booking is complete",
    "successfully booked",
)


# A side reply that says the booking is being made NOW is the same false statement: CF-06 (golden
# run 2026-12-11) heard "Got it — I'll book your Men's Haircut…", "Great — I'll book you in." and
# "Got it, booking that now." while the hold was still pending and nothing was ever committed. A
# promise with a condition on it ("I'll book it as soon as you say yes") is a pending sentence and
# stays.
_WILL_BOOK = re.compile(
    r"\b(?:i'?ll|i will|i'?m going to|i am going to)\s+(?:go ahead and\s+|now\s+)?"
    r"(?:book|confirm|lock)\b|\bbooking (?:you|that|it|this)\b"
)
_ON_CONDITION = re.compile(r"\b(?:once|when|if|after|as soon as|unless|shall|should|want)\b")
_SENTENCE = re.compile(r"[^.?!]+[.?!]?")


def _says_it_is_booking(lowered: str) -> bool:
    """Whether a sentence of ``lowered`` says the booking is being made, with no condition or
    question in it."""
    return any(
        _WILL_BOOK.search(sentence)
        and not _ON_CONDITION.search(sentence)
        and not sentence.rstrip().endswith("?")
        for sentence in _SENTENCE.findall(lowered)
    )


def _claims_completion(text: str) -> bool:
    """True when a reply asserts the action already happened, or that it is happening now.

    Used only for the side reply issued DURING a pending confirmation, where such a claim is
    necessarily false — the commit has not run, and the caller is being asked to authorise it.
    """
    lowered = text.translate(_APOSTROPHES).lower()
    return any(claim in lowered for claim in _COMPLETION_CLAIMS) or _says_it_is_booking(lowered)


SESSION_ENDED: dict[str, bool] = {"session_ended": True}
"""The resume value the API sends when a conversation ends with the gate armed (P8).

Not an answer the caller gave, so it is never classified: ``confirm`` releases the hold and says
the session ended, which is what happened — not that the caller declined. Structured, so no words
can be read as it; a client that sends it as a tap only releases its own hold.
"""


def _session_ended(answer: Any) -> bool:
    return isinstance(answer, dict) and answer.get("session_ended") is True


GATE_UNHEARD: dict[str, bool] = {"gate_unheard": True}
"""The resume value the API sends when a run proposed a hold after its client had gone.

The caller left the exchange first — the agent cancelled the request, the app closed it, or the
voice stage stopped waiting — so the question never reached them and nobody will answer it. Like
:data:`SESSION_ENDED` it is never classified: ``confirm`` releases the hold and says the caller
never heard it, so the thread's next request runs as asked instead of meeting a proposal the
caller had moved on from (audit 2026-10-14).
"""


def _gate_unheard(answer: Any) -> bool:
    return isinstance(answer, dict) and answer.get("gate_unheard") is True


GATE_RESTATED: dict[str, bool] = {"gate_restated": True}
"""The resume value the API sends when it re-states an armed gate over a barge-in.

Not an answer: the caller's words that turn are withheld, because the utterance that caused a
barge-in must not answer a question they may not have heard. ``confirm`` asks the same question
again and counts it under :data:`RESTATES_KEY` in the interrupt it re-arms, so the count lives in
the thread's checkpoint with the hold it belongs to — and reaches the next turn on any task. It
never counts as an unclear answer and never reaches the side model. Structured, so no words can be
read as it.
"""

RESTATES_KEY = "restated"
"""How many times the API has re-stated this hold's question over a barge-in (:data:`GATE_RESTATED`),
in the gate's interrupt. Absent until the first. The API re-states over a barge-in at most once per
hold (``api._must_restate_gate``): on 2026-11-27 a caller who talked over the long readback every
time heard it nine times in two calls and could only ever answer it by tapping."""


def _gate_restated(answer: Any) -> bool:
    return isinstance(answer, dict) and answer.get("gate_restated") is True


GATE_SHORT_ASKED: dict[str, bool] = {"gate_short_asked": True}
"""The resume value the API sends when a bare yes comes over a readback that was not fully heard
and the one restatement is spent (#270). Not an answer: ``confirm`` asks one short yes/no question
in its place (:func:`short_question`), naming the business, the service and the time, and the
caller's words that turn are withheld. Structured, so no words can be read as it."""

GATE_UNHEARD_CARRIED: dict[str, bool] = {"gate_unheard_carried": True}
"""The resume value the API sends when a turn whose words never arrived (a failed transcription)
meets a readback that was cut before it was heard. Not an answer: ``confirm`` re-arms the same
interrupt marked :data:`UNHEARD_KEY`, so the fact lives in the checkpoint with the gate and reaches
the next turn on any task, after any restart."""

UNHEARD_KEY = "readback_unheard"
"""Set in the gate's interrupt while the reply that last asked it is known not to have been fully
heard. Every later question or re-ask is a new reply and carries no mark. Read by the API only;
never on the wire."""


def _gate_short_asked(answer: Any) -> bool:
    return isinstance(answer, dict) and answer.get("gate_short_asked") is True


def _gate_unheard_carried(answer: Any) -> bool:
    return isinstance(answer, dict) and answer.get("gate_unheard_carried") is True


def short_question(pending: Mapping[str, Any]) -> str:
    """The one short yes/no question that replaces the whole readback after it was cut twice.

    Composed from the hold's own facts, never from model text: the business, the service and the
    time, each only when the hold carries it. A bare yes to this question, fully heard, is consent
    to exactly what it names."""

    def text(key: str) -> str:
        value = pending.get(key)
        return value.strip() if isinstance(value, str) else ""

    service, venue = text("service"), text("business_name")
    where = f" at {venue}" if venue else ""
    at = ""
    raw = text("start_at")
    if raw:
        try:
            moment = datetime.fromisoformat(raw)
            zone = text("time_zone")
            if zone:
                try:
                    moment = moment.astimezone(ZoneInfo(zone))
                except (ZoneInfoNotFoundError, ValueError):
                    pass
            at = spoken_datetime(moment)
        except ValueError:
            pass
    action = pending.get("action")
    if action == HoldAction.CANCEL:
        ask = f"Should I cancel your {service or 'booking'}{where}{f' on {at}' if at else ''}?"
    elif action == HoldAction.RESCHEDULE:
        ask = f"Should I move your {service or 'booking'}{where}{f' to {at}' if at else ''}?"
    elif action == HoldAction.JOIN_WAITLIST:
        ask = f"Should I add you to the waitlist for {service or 'it'}{where}?"
    else:
        ask = f"Should I book {service or 'it'}{where}{f' on {at}' if at else ''}?"
    return f"{ask} Please answer yes or no."


RECEIVED_AT_KEY = "received_at"
"""When the API received a gate answer, on the answer itself (an ISO instant on the backend's
clock). The answer is a resume value, so the stamp lives in the checkpoint and reads the same on
every replay of ``confirm``, on every task and after any restart: whether a yes came in time is
decided by when it arrived, never by when the node happens to run again (#274)."""


def backend_now(backend: Any) -> datetime:
    """The backend's own clock: the stub's is injectable and the real client's is the wall clock,
    both as ``_now``; a backend with neither is read at the wall clock."""
    clock = getattr(backend, "_now", None)
    return clock() if callable(clock) else datetime.now(UTC)


def stamp_receipt(value: Any, at: datetime) -> Any:
    """``value``, a gate answer the API is about to resume with, carrying the instant it arrived.

    A typed or spoken answer becomes ``{"text": ..., "received_at": ...}``, which every reader of
    an answer already takes (``_answer_text``); a structured one gains the key. Anything else
    (``None``) is returned as it came."""
    stamp = at.isoformat()
    if isinstance(value, str):
        return {"text": value, RECEIVED_AT_KEY: stamp}
    if isinstance(value, dict):
        return {**value, RECEIVED_AT_KEY: stamp}
    return value


def _received_at(answer: Any) -> datetime | None:
    """The instant a stamped answer arrived; ``None`` for one with no readable stamp (a checkpoint
    from before the stamp existed, or an answer resumed outside the API)."""
    raw = answer.get(RECEIVED_AT_KEY) if isinstance(answer, dict) else None
    if not isinstance(raw, str):
        return None
    try:
        at = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return at if at.tzinfo is not None else None


def delegated_answer(text: str) -> dict[str, Any]:
    """The resume value the API sends when an ``ask_the_concierge`` request reaches an armed gate.

    The agent chose to delegate, not to pass on an answer, and "yes, please go ahead" in its
    wording committed a booking as if the caller had said it (P7). So a delegated answer is never
    a yes or a no (``_decide``), even when it carries the caller's own transcript of the turn
    (audit 2026-10-14): only ``submit_gate_answer`` may resolve the gate. It is otherwise an
    answer like any other, read from the caller's words when they came, else the agent's: one that
    asks for something else ("I'd like Tuesday instead") releases the hold and becomes the caller's
    turn, and anything else — an unrelated question included (EC-010) — gets the side reply with
    the hold kept.
    """
    return {"text": text, "delegated": True}


def _delegated(answer: Any) -> bool:
    return isinstance(answer, dict) and answer.get("delegated") is True


def _decide(answer: Any, action: str | None = None) -> Confirmation:
    """The gate's decision on a resume value: a session that ended, or a question its caller never
    heard, is a no, never a guess, and a delegated answer is neither a yes nor a no
    (``delegated_answer``). ``action`` is the held one, read by ``classify_confirmation``."""
    return decide_with_reason(answer, action)[0]


def decide_with_reason(answer: Any, action: str | None = None) -> tuple[Confirmation, str]:
    """:func:`_decide`, with the rule that decided it (:func:`classify_with_reason`)."""
    if _session_ended(answer):
        return Confirmation.NO, "session_ended"
    if _gate_unheard(answer):
        return Confirmation.NO, "gate_unheard"
    if _delegated(answer):
        return Confirmation.UNCLEAR, "delegated"
    return classify_with_reason(answer, action)


# Words that ask for something OTHER than what the gate read back: "Tuesday instead", "anyone
# else?", "can we move it?", "make it later". Each is a request on its own, in any position and in
# a question as much as a statement, so one is enough. A word that also opens ordinary consent or
# an ordinary question is left out: "actually" ("actually, yes"), "what about" ("what about the
# price?"), "I'd like" ("I'd like to know the price"). What those open is caught by what follows,
# or it gets the short re-ask the caller got before.
_COURSE_CHANGE = frozenset(
    {
        "instead",
        "rather",
        "different",
        "another",
        "other",
        "else",
        "change",
        "switch",
        "swap",
        "move",
        "earlier",
        "later",
        "sooner",
        "prefer",
    }
)
_COURSE_CHANGE_PHRASES = ("make it",)
# A course-change word that names the held action itself: at a move's gate "move" is the thing
# being agreed to ("Yes, go ahead and move, yes."), not another request. Dev call C (2 Dec,
# 4b1b5cb3) said yes over a move readback eight times and every hold was released for the word
# "move"; the k=20 runs of ``dev_call_c_move_to_next_day_same_time`` failed 8/20 the same way. A
# move to another day or time is still caught by the day-or-time rule below.
_ACTION_OWN_WORDS: dict[str, frozenset[str]] = {HoldAction.RESCHEDULE.value: frozenset({"move"})}
# Words that name WHEN. One is a new request only when the readback does not already say it, since
# a caller often echoes what they heard ("Saturday at one, yes", "is that in the morning?"), and an
# echo is a question about the hold or a yes to it, never another booking. "one" is absent: it is a
# pronoun ("that one") far more often than an hour; "1" is not. "may" is absent for the same reason.
_WHEN_WORDS = frozenset(
    {
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "today",
        "tonight",
        "tomorrow",
        "weekend",
        "week",
        "fortnight",
        "next",
        "morning",
        "afternoon",
        "evening",
        "midday",
        "noon",
        "midnight",
        "lunchtime",
        "half",
        "quarter",
        "o'clock",
        "oclock",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "january",
        "february",
        "march",
        "april",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    }
)
_CLOCK = re.compile(r"(\d{1,2})(?::(\d{2}))?(am|pm)?")
_DAY_OF_MONTH = re.compile(r"(\d{1,2})(?:st|nd|rd|th)")
# A day or time is a request only in an answer this short. Longer, the caller is talking rather
# than answering (``_TERSE_ANSWER_WORDS``' reasoning), and a day said in passing is not another
# booking: the 2026-08-25 complaint at the gate quoted "tomorrow at this time" from the proposal.
_SHORT_ANSWER_WORDS = 10
# Opening a question ABOUT something ("what's on today?", "when is it?"): a day in it is what the
# caller asks about, not a booking they want (EC-010). "what about" and "how about" propose instead.
_QUESTION_WORDS = frozenset(
    {
        "what",
        "what's",
        "whats",
        "when",
        "when's",
        "whens",
        "where",
        "where's",
        "wheres",
        "who",
        "who's",
        "whos",
        "why",
        "which",
        "how",
        "how's",
        "hows",
    }
)


def _words(text: str) -> list[str]:
    """Lower-cased words, apostrophes folded (``classify_confirmation``'s rule), punctuation gone."""
    return re.sub(r"[,.!?;]", " ", text.translate(_APOSTROPHES).lower()).split()


def _asks_about_something(words: list[str]) -> bool:
    """Whether the answer is a wh-question once its opening yes, no or filler is set aside."""
    rest = list(words)
    while rest and (rest[0] in _FILLERS or rest[0] in _AFFIRMATIVE or rest[0] in _NEGATIVE):
        rest.pop(0)
    return bool(rest) and rest[0] in _QUESTION_WORDS and rest[1:2] != ["about"]


def _spoken_when(word: str) -> tuple[str, ...]:
    """``word`` as the readback says it, when it names a day or a time: "3pm" is ("three",),
    "10:30" is ("ten", "half"), "21st" is ("twenty-first",). Empty when it names neither."""
    if word in _WHEN_WORDS:
        return (word,)
    if day := _DAY_OF_MONTH.fullmatch(word):
        return (spoken_ordinal(int(day[1])),) if 1 <= int(day[1]) <= 31 else ()
    clock = _CLOCK.fullmatch(word)
    if clock is None:
        return ()
    hour, minutes, meridiem = int(clock[1]), clock[2], clock[3]
    if minutes is None and meridiem is None:
        # A bare number is an hour only on a clock face: "4" is, "45" (a price) is not.
        return (spoken_number(hour),) if 1 <= hour <= 12 else ()
    if hour > 23:
        return ()
    minute = int(minutes or 0)
    if minute == 45:
        hour += 1  # the readback says "quarter to four" for 3:45
    said = spoken_number(hour % 12 or 12)
    marker = {0: (), 15: ("quarter",), 30: ("half",), 45: ("quarter",)}
    return (said, *marker.get(minute, (spoken_number(minute),)))


def _answer_text(answer: Any) -> str:
    """The words of a gate answer: a typed or spoken string, or a structured answer's ``text``.

    "" for a tap (``confirmed``), a session that ended and a question never heard: those say yes or
    no and nothing else, as ``classify_confirmation`` reads them."""
    if isinstance(answer, dict):
        if (
            isinstance(answer.get("confirmed"), bool)
            or _session_ended(answer)
            or _gate_unheard(answer)
            or _gate_restated(answer)
            or _gate_short_asked(answer)
            or _gate_unheard_carried(answer)
        ):
            return ""
        answer = answer.get("text")
    return answer if isinstance(answer, str) else ""


def _words_to_judge(answer: Any) -> bool:
    """Whether a gate answer is one the model judges under ``model_decides`` (#286): anything
    the caller said or typed. A tap, a payment or approval report, a session that ended and a
    question never heard are structural and read as they always were."""
    if is_payment_report_shaped(answer) or is_approval_report_shaped(answer):
        return False
    return not (
        isinstance(answer, dict)
        and (
            isinstance(answer.get("confirmed"), bool)
            or _session_ended(answer)
            or _gate_unheard(answer)
        )
    )


def carries_new_request(answer: Any, readback: str = "", *, action: str | None = None) -> bool:
    """Whether a gate answer asks for something other than ``readback``, the question it answers.

    True when it says a course-change word (``_COURSE_CHANGE``: "instead", "else", "move", …) or
    "make it", at any length. Also true when a short answer that is not a wh-question names a day
    or time the readback does not ("Tuesday", "4pm", "next week", "the 21st", "half past three").
    Deterministic and deliberately narrow: a service or a venue named without a course-change word
    ("with Sarah") is not caught, and gets the short re-ask as before.

    Never a yes. Its only effect is that ``confirm`` releases the hold and gives the caller's words
    to the agent as their turn, so being wrong costs a proposal made again, never a booking — and
    a "yes" that carries one is not consent to the readback either: "yes, book it for Tuesday" to
    a Saturday proposal reads as consent to ``classify_confirmation``, which cannot see the day.

    ``action`` is the held action (``HoldAction``'s value). A course-change word that names that
    action itself (``_ACTION_OWN_WORDS``: "move" at a move's gate) is not a request on its own.
    """
    words = _words(_answer_text(answer))
    if not words:
        return False
    joined = f" {' '.join(words)} "
    own = _ACTION_OWN_WORDS.get(str(action), frozenset())
    if any(word in _COURSE_CHANGE and word not in own for word in words) or any(
        f" {phrase} " in joined for phrase in _COURSE_CHANGE_PHRASES
    ):
        return True
    if len(words) > _SHORT_ANSWER_WORDS or _asks_about_something(words):
        return False
    heard = set(_words(readback))
    heard |= {part for word in heard for part in word.split("-")}
    return any(token not in heard for word in words for token in _spoken_when(word))


# Words that ask to see the proposal again, not to answer it: dev call d3a55502 (2026-11-27), "The
# caller cannot see a Confirm button … Please reset or resend the booking confirmation". Each is
# matched as whole words, in any position. Restating is never consent, so a false match costs one
# repeated question and nothing else.
_SEE_IT_AGAIN = (
    "resend",
    "re-send",
    "send it again",
    "send that again",
    "send it back",
    "send again",
    "send me the confirmation",
    "send the confirmation",
    "show it again",
    "show that again",
    "show me it",
    "show me the confirm",
    "show me the confirmation",
    "show me the booking",
    "show the confirm",
    "show the confirmation",
    "show the booking",
    "show the card",
    "show the button",
    "bring it back",
    "put it back",
    "can't see",
    "cant see",
    "cannot see",
    "can not see",
    "don't see",
    "dont see",
    "do not see",
    "not seeing",
    "can't find the",
    "cannot find the",
    "button",
    "confirm card",
    "confirmation card",
    "booking card",
    "on my screen",
    "on the screen",
    "reset",
)


def asks_to_see_the_proposal(text: str) -> bool:
    """Whether ``text`` asks for the held proposal to be shown or sent again ("I can't see the
    confirm button", "resend it"), rather than answering it.

    Never a yes or a no: the API answers such a request at an armed gate by re-stating the gate —
    the readback and its card again — and the hold stays exactly as it was."""
    joined = f" {' '.join(_words(text))} "
    return any(f" {phrase} " in joined for phrase in _SEE_IT_AGAIN)


def _new_request(answer: Any, readback: str, action: str | None = None) -> str | None:
    """The words to hand the agent as the caller's turn when ``answer`` ends the gate by asking for
    something else (``carries_new_request``); ``None`` otherwise."""
    return _answer_text(answer) if carries_new_request(answer, readback, action=action) else None


def _principal(config: RunnableConfig) -> Principal:
    """Read the verified principal out-of-band; fail closed (FR-012)."""
    principal = (config or {}).get("configurable", {}).get(PRINCIPAL_CONFIG_KEY)
    if not isinstance(principal, Principal):
        raise PermissionError("no verified principal in config — refusing to act")
    return principal


def _calls_tools(message: Any) -> bool:
    """True when ``message`` is a model step that called tools, parsed or not.

    A call whose arguments did not parse lands in ``invalid_tool_calls``, not ``tool_calls``, yet
    the provider clients still send it back as one of the assistant's calls, so it needs an answer
    like any other."""
    return isinstance(message, AIMessage) and bool(message.tool_calls or message.invalid_tool_calls)


def _invalid_call_answers(message: AIMessage) -> list[ToolMessage]:
    """One error answer per call in ``message.invalid_tool_calls``, on its own id. Never run.

    langchain puts a call whose arguments are not valid JSON there, not in ``tool_calls``, but
    ``langchain_openai`` sends both lists back as the assistant's ``tool_calls`` (and Bedrock keeps
    the ``toolUse`` block in the content), so leaving it unanswered gets the next model call
    refused, and every later turn on the thread with it. A call with no id is skipped, as
    ``answer_unanswered_tool_calls`` skips one: there is nothing to answer it on. An id the
    parsed calls already carry is theirs to answer, so none is answered twice. Only the tool's
    name reaches the log, never the arguments (INV-004).
    """
    taken = {call.get("id") for call in message.tool_calls}
    answers: list[ToolMessage] = []
    for call in message.invalid_tool_calls:
        call_id = call.get("id")
        if not call_id or call_id in taken:
            continue
        taken.add(call_id)
        name = call.get("name") or "the tool"
        logger.info("tool call with unparseable arguments answered, not run tool=%s", name)
        answers.append(
            ToolMessage(
                content=(
                    f"Not run: the arguments to {name} were not valid JSON. Nothing was done. "
                    f"Fix them and call {name} again."
                ),
                tool_call_id=call_id,
                status="error",
            )
        )
    return answers


def _is_first_turn(messages: Sequence[Any]) -> bool:
    """True when the caller has said exactly one thing and nothing has answered yet.

    Counts HUMAN messages rather than tracking a flag in state: the agent node re-runs on every
    tool round-trip within a single turn, and it replays wholesale on a resume, so anything
    increment-based would greet twice (or never). One human message and no assistant reply is the
    same fact however many times the node runs.
    """
    return sum(1 for m in messages if isinstance(m, HumanMessage)) == 1 and not any(
        isinstance(m, AIMessage) for m in messages
    )


GROUNDING_MARK = "concierge_grounding"
# Optional list in ``config["configurable"]`` where ``_hold_question_reply`` appends every tool call
# and result it runs while a hold stays open (FX-10, PT-05), so the eval trace and grading adapter
# see them without leaking raw tool results onto the interrupt payload or into the checkpoint.
HOLD_QUESTION_TOOLS_CONFIG_KEY = "concierge_hold_question_tools"

# The caller memory card (FR-001..FR-005): how long one caller's card is reused (FR-005 — a revoked
# consent stops showing within this), how long each read may take before the turn goes on without
# a card (FR-002), and how many callers' cards one process keeps.
CARD_TTL_SECONDS = 60.0
CARD_READ_TIMEOUT_SECONDS = 2.0
_CARD_CACHE_MAX = 2048
"""On a reply the grounding check flagged (prototype): what it flagged, and what survived the one
corrective pass. Read by the eval harness and the trace; never sent to the caller."""


def _modality(config: RunnableConfig) -> str:
    """Read the caller's modality out-of-band, defaulting to text.

    It selects the system prompt's register (spoken vs written) and keeps a voice turn on the fast
    tier (:func:`_turn_tier`); it never widens what the concierge may do. Unset or unknown means
    text, so a missing value degrades to the stricter written form rather than to nothing.
    """
    modality = (config or {}).get("configurable", {}).get(MODALITY_CONFIG_KEY)
    return modality if modality == "voice" else "text"


def _with_turn_context(system: SystemMessage, context: str) -> SystemMessage:
    """``system`` with the turn's facts after it (#286). After the cache point when there is one,
    so the cached prefix stays byte-identical; appended to the text otherwise."""
    if isinstance(system.content, list):
        return SystemMessage(content=[*system.content, {"type": "text", "text": context}])
    return SystemMessage(content=f"{system.content}\n\n{context}")


# A turn escalates once it has made this many agent passes: passes 1 and 2 run on the fast tier,
# every later one on the deep tier (fast-deep-lane-routing A3, TC-013). A turn that answers within
# two passes — a lookup and its reply — never touches the deep tier.
_DEEP_AFTER_PASSES = 2


_QUESTION_WORD = re.compile(
    r"^\s*(?:what|when|where|which|who|whose|why|how|is|are|was|were|can|could|do|does|did|"
    r"will|would|should|shall|has|have|any|anything|got)\b",
    re.IGNORECASE,
)


def _asks_a_question(said: object) -> bool:
    """Whether a caller's unclear answer at an open hold is a question: it ends in "?" or starts
    with a question word (a voice transcript often has no "?"). Golden round 5, FX-10."""
    text = str(said or "").strip()
    return text.endswith("?") or bool(_QUESTION_WORD.match(text))


_TERM_OBJECTION = re.compile(
    r"[$£€]\s*\d"
    r"|\b(?:price|prices|pricey|pricy|cost|costs|fee|fees|rate|rates|cheap|cheaper|cheapest"
    r"|expensive|steep|overpriced|budget|discount|pay|paying|charge|charged"
    r"|dollars?|bucks|pounds?|euros?)\b"
    r"|\b(?:but\s+not|only\s+if|unless|too\s+(?:much|high|late|early|far|long|short)"
    r"|not\s+(?:at|for|with|on)\s+(?:that|this|those))\b",
    re.IGNORECASE,
)


def _objects_to_terms(said: object) -> bool:
    """Whether a caller's unclear answer at an open hold objects to a price or term ("Yes, but not
    at that price.", golden CF-04) and needs read tools rather than the tool-less side reply."""
    return bool(_TERM_OBJECTION.search(str(said or "")))


def _decided_tier(messages: Sequence[Any], modality: str, decides: bool) -> ModelTier:
    """:func:`_turn_tier`, except that with ``model_decides`` on a voice turn is served on the
    deep tier (#286), each call bounded by a timeout that falls back to fast
    (``_invoke_bounded``). Reads message types and the channel only, never a principal."""
    if decides and modality == "voice":
        return ModelTier.DEEP
    return _turn_tier(messages, modality)


def _turn_tier(messages: Sequence[Any], modality: str) -> ModelTier:
    """The tier the current caller turn's next model call is served on (FR-008…FR-011, FR-016).

    A turn is everything since the caller's latest ``HumanMessage``. A new caller message starts
    one; a gate answer resumed through ``Command(resume=...)`` adds no ``HumanMessage``, so it
    continues the turn that raised the gate, at the tier that turn had reached (FR-011). The one
    gate answer that does append one — the caller asking for something else (``confirm``'s
    change-of-course path) — is the caller's new request, so it starts a new turn on fast.

    Counted from the history rather than kept in state, for the reason ``_is_first_turn`` gives: the
    agent node re-runs on every tool round-trip and ``confirm`` replays on a resume, while the
    count of agent replies since the caller spoke is the same fact however often it is read. The
    history is the checkpoint, so the tier survives the round-trip by construction.

    Reads message types only — never the principal (INV-003). Voice is always fast: the voice
    gateway gives up on a brain call after 45 seconds, and an escalated turn can take longer.
    With ``model_decides`` on, :func:`_decided_tier` serves a voice turn on deep instead.
    """
    if modality == "voice":
        return ModelTier.FAST
    passes = 0
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage):
            passes += 1
    return ModelTier.DEEP if passes >= _DEEP_AFTER_PASSES else ModelTier.FAST


# Hold actions that propose a specific instant, and so must carry an aware ``start_at`` in
# addition to a timezone. CANCEL holds an existing booking by reference and legitimately has no
# ``start_at`` of its own — it still must carry a timezone (inherited from the booking it cancels;
# see ``Hold.timezone``'s docstring in ``tools/contracts.py``), just not an anchored instant.
_SLOT_TAKING_ACTIONS = frozenset({"create", "reschedule", "join_waitlist"})


def _hold_is_anchored(hold: dict) -> bool:
    """True when a hold artifact carries a determinate clock (FR-008/INV-001/INV-003).

    Backstop for the gate, not the primary defence — ``Hold`` already enforces ``IanaTimezone`` and
    ``AwareDatetime`` at construction (``tools/contracts.py``), so today's stub can never produce an
    unanchored hold. This exists for when that guarantee is weaker than assumed: a future real
    backend swap (P2), or any artifact that reaches the gate some other way. The artifact here is a
    JSON-mode ``model_dump`` — ``start_at`` is an ISO **string**, not a ``datetime`` — so "aware"
    means it parses and carries a UTC offset. A malformed or absent value is treated as unanchored
    rather than raising, per INV-003 ("an absent or unknown timezone is an error state, never a
    silent default") — this check itself must never crash the turn.
    """
    timezone = hold.get("timezone")
    if not isinstance(timezone, str) or not timezone:
        return False
    try:
        ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError):
        return False

    if hold.get("action") not in _SLOT_TAKING_ACTIONS:
        return True

    start_at = hold.get("start_at")
    if not isinstance(start_at, str) or not start_at:
        return False
    try:
        parsed = datetime.fromisoformat(start_at)
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() is not None


_OUTCOME_LINES = {
    "create": "Nothing was booked.",
    "reschedule": "Their original booking is unchanged.",
    "cancel": "The booking was not cancelled.",
    "join_waitlist": "They were not added to the waitlist.",
}
"""What is true for the caller when a held action did NOT go through, keyed by ``HoldAction`` value.

Appended wherever the brain knows the action and knows the outcome (a decline, a refused commit):
"nothing was booked" is the wrong sentence for a cancel, and a bare "refused" leaves the model to
guess which of the caller's bookings is still standing. Never used when the outcome is unknown.
"""

_GENERIC_OUTCOME_LINE = "Nothing was changed."


def _outcome_line(action: object) -> str:
    return _OUTCOME_LINES.get(str(action), _GENERIC_OUTCOME_LINE)


WAITLIST_NEXT_STEP = "You'll get a notification if a spot opens."
"""What happens after a waitlist join, said after every join (golden W01, 2026-12-11: 0 of 4).

True of the product as Go runs it (waitlist rev 5, FR-029..FR-033): a freed time is held and
offered to the first fitting entry, who is told in their feed and by push. Go does the telling,
not the concierge, so it is never "I'll let you know"."""

_WAITLIST_COMMITTED = "Added to the waitlist:"
"""How the commit note of a waitlist join begins (:func:`_committed_content`)."""

NEXT_STEP_MARK = "concierge_next_step"
"""``additional_kwargs`` key on a reply that had :data:`WAITLIST_NEXT_STEP` added in code. The API
reads it to send the words in place of the ones the model streamed."""

# A sentence that already says what happens next: "I'll let you know if a spot opens", "you'll get
# a notification", "we'll message you when a slot comes up".
_SAYS_NEXT_STEP = re.compile(
    r"\b(?:notif\w*|let you know|message you|text you|ping you|be in touch|get a message"
    r"|tell you (?:if|when|as soon))\b"
    r"|\b(?:if|when|once|as soon as)\s+(?:an?\s+|one\s+|something\s+)?"
    r"(?:spot|slot|time|opening|place|appointment)s?\s+"
    r"(?:opens?|frees?|comes? up|becomes? (?:free|available))",
    re.IGNORECASE,
)


def _joined_waitlist_this_turn(messages: Sequence[Any]) -> bool:
    """Whether a waitlist join was committed since the caller's latest turn."""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return False
        if (
            isinstance(message, ToolMessage)
            and message.name == "confirm_hold"
            and str(message.content).startswith(_WAITLIST_COMMITTED)
        ):
            return True
    return False


def with_waitlist_next_step(text: str) -> str:
    """``text`` with :data:`WAITLIST_NEXT_STEP` after it, unless it already says what happens
    next."""
    if _SAYS_NEXT_STEP.search(text):
        return text
    said = text.rstrip()
    if said and not said.endswith((".", "!", "?")):
        said += "."
    return f"{said} {WAITLIST_NEXT_STEP}".strip()


_COMMIT_LEAD_PREFIXES: tuple[tuple[str, str], ...] = (
    ("Booked and confirmed: ", "Booked: "),
    ("Moved and confirmed: ", "Moved: "),
    ("Move requested: ", "Move requested: "),
    ("Requested: ", "Booking requested: "),
    ("Cancelled: ", "Cancelled: "),
)
_COMMIT_MENTIONED = re.compile(
    r"\b(?:booked|booking\s+(?:is|request)|moved|rescheduled|cancel(?:led|ed)"
    r"|requested|all\s+set|you(?:'re|\s+are)\s+(?:booked|in))\b",
    re.IGNORECASE,
)
_ON_WEEKDAY_FULL_DATE = re.compile(
    r"\bon (Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
    r" the [a-z-]+ of [A-Z][a-z]+\b"
)
_DAY_PART_PHRASE = re.compile(r" in the (?:morning|afternoon|evening)\b")
_CANCELLED_BOOKING_TURN_REMINDER = (
    "Turn reminder: my_bookings returned a booking with status 'cancelled'. If the caller asked "
    "about it, open your reply by confirming it is cancelled (with any reason shown) before "
    "offering replacement times."
)


def _cancelled_booking_seen_this_turn(messages: Sequence[Any]) -> bool:
    """Whether ``my_bookings`` returned a cancelled booking since the caller last spoke (CR-08)."""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return False
        if not isinstance(message, ToolMessage) or message.name != "my_bookings":
            continue
        raw = message.content
        if isinstance(raw, str):
            try:
                parsed: Any = json.loads(raw)
            except ValueError:
                continue
        else:
            parsed = raw
        rows: Any = parsed.get("bookings") if isinstance(parsed, Mapping) else parsed
        if isinstance(rows, list) and any(
            isinstance(item, Mapping) and str(item.get("status", "")).lower() == "cancelled"
            for item in rows
        ):
            return True
    return False


def _booking_commit_lead_after_calendar_write(messages: Sequence[Any]) -> str | None:
    """Short past-tense booking confirmation when a non-waitlist ``confirm_hold`` committed and a
    calendar write also succeeded later in the same turn (FX-31, golden CQ-02)."""
    saw_cal_write = False
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return None
        if isinstance(message, AIMessage) and not message.tool_calls:
            return None
        if not isinstance(message, ToolMessage):
            continue
        if (
            message.name in _CALENDAR_WRITE_LEAD_TOOLS
            and getattr(message, "status", None) != "error"
        ):
            raw = message.content
            data: Any = raw
            if isinstance(raw, str):
                try:
                    data = json.loads(raw)
                except ValueError:
                    data = None
            if not isinstance(data, Mapping) or data.get("saved") is not False:
                saw_cal_write = True
            continue
        if message.name == "confirm_hold" and saw_cal_write:
            text = str(message.content)
            for old_prefix, new_prefix in _COMMIT_LEAD_PREFIXES:
                if text.startswith(old_prefix):
                    head = text.split(". Tell the caller", 1)[0].strip()
                    lead = new_prefix + head[len(old_prefix) :]
                    return lead if lead.endswith(".") else f"{lead}."
            return None
    return None


def _compact_commit_lead(lead: str) -> str:
    """Shorten a booking confirmation lead losslessly (keeping service, staff, business, weekday,
    time, and any venue time-zone label)."""
    short = re.sub(
        r"(?<!,)\s+(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b",
        r", \1",
        _ON_WEEKDAY_FULL_DATE.sub(r"\1", lead),
        count=1,
    )
    short = _DAY_PART_PHRASE.sub("", short)
    return re.sub(r"\s{2,}", " ", short).strip()


def _with_booking_commit_lead(drafted: str, commit_lead: str, *, limit: int) -> str:
    """Prepend ``commit_lead`` when a post-commit reply after a calendar write omitted the booking
    outcome (FX-31, CQ-02), staying within ``limit`` words."""
    if _COMMIT_MENTIONED.search(drafted):
        return drafted
    body = drafted.strip()
    if not body:
        return _compact_commit_lead(commit_lead)
    date_short = re.sub(
        r"(?<!,)\s+(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b",
        r", \1",
        _ON_WEEKDAY_FULL_DATE.sub(r"\1", commit_lead),
        count=1,
    )
    compact = _compact_commit_lead(commit_lead)
    for lead in (commit_lead, date_short, compact):
        candidate = f"{lead} {body}"
        if len(candidate.split()) <= limit:
            return candidate
    compact_body = _DAY_PART_PHRASE.sub("", body)
    candidate = f"{compact} {compact_body}"
    if len(candidate.split()) <= limit:
        return candidate
    return candidate


_REFERENCE_IN_APP = (
    "The booking's reference is in the caller's app. Never read out a booking reference, a code, "
    "or any identifier, and never offer to; if they ask for it, say it is in the app."
)


_CALENDAR_WRITE_LEAD_TOOLS = frozenset(
    {"add_calendar_item", "change_calendar_item", "remove_calendar_item", "mark_calendar_item_done"}
)
_CLOCK_HHMM = re.compile(r"^(\d{1,2}):(\d{2})$")
_WEEKDAY_ORDINAL = re.compile(
    r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday) the [a-z]+(?:-[a-z]+)?\b"
)
_ON_WEEKDAY = re.compile(r"\bon (Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b")


def _short_calendar_clock(raw: Any) -> str | None:
    """``"20:00"`` -> ``"8"``, ``"20:30"`` -> ``"8:30"``, ``"00:00"`` -> ``"midnight"``."""
    if not isinstance(raw, str):
        return None
    match = _CLOCK_HHMM.match(raw.strip())
    if not match:
        return None
    hour, minute = int(match.group(1)), int(match.group(2))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    if hour == 0 and minute == 0:
        return "midnight"
    h12 = hour % 12 or 12
    return str(h12) if minute == 0 else f"{h12}:{minute:02d}"


def _short_calendar_day(raw: Any) -> str | None:
    """``"2026-07-18"`` -> ``"Saturday"``."""
    if not isinstance(raw, str):
        return None
    try:
        return date.fromisoformat(raw.strip()).strftime("%A")
    except ValueError:
        return None


def _calendar_write_lead_pair(
    name: str, data: Mapping[str, Any], args: Mapping[str, Any]
) -> tuple[str, str] | None:
    """Short past-tense ``(full, compact)`` summary for one succeeded calendar write (FX-29).

    Returns ``None`` for refusals, clashes, errors, or payloads without a title.
    """
    if data.get("saved") is False:
        return None
    if name == "remove_calendar_item" and data.get("deleted") is not True:
        return None
    title = str(data.get("title") or "").strip()
    if not title:
        return None
    short_t = _short_calendar_clock(args.get("start") or args.get("due"))
    short_d = _short_calendar_day(args.get("day"))
    if name == "change_calendar_item":
        if short_d and short_t:
            return f"Moved {title} to {short_d} at {short_t}.", f"Moved {title} to {short_t}."
        if short_t:
            line = f"Moved {title} to {short_t}."
            return line, line
        if short_d:
            line = f"Moved {title} to {short_d}."
            return line, line
        if args.get("move_to_calendar"):
            cal = str(data.get("calendar") or args["move_to_calendar"]).strip()
            if cal:
                line = f"Moved {title} to {cal}."
                return line, line
        line = f"Updated {title}."
        return line, line
    if name == "add_calendar_item":
        if short_d and short_t:
            return f"Added {title} for {short_d} at {short_t}.", f"Added {title} at {short_t}."
        if short_t:
            line = f"Added {title} at {short_t}."
            return line, line
        if short_d:
            line = f"Added {title} for {short_d}."
            return line, line
        line = f"Added {title}."
        return line, line
    if name == "remove_calendar_item":
        line = f"Removed {title}."
        return line, line
    if name == "mark_calendar_item_done":
        state = "done" if data.get("done") is not False else "not done"
        line = f"Marked {title} {state}."
        return line, line
    return None


def _prepend_same_turn_calendar_writes(
    summary: str,
    messages: Sequence[Any],
    current_results: Sequence[Any],
    *,
    limit: int = SPOKEN_WORD_LIMIT,
) -> str:
    """Announce calendar writes that succeeded earlier in this caller turn ahead of a hold
    readback, fitted within ``limit`` words (FX-29, golden CL-08).

    A booking hold jumps straight from ``gate`` to ``confirm``'s interrupt with no agent text
    turn in between, so without leading the readback here a same-turn calendar move/add/delete
    goes unannounced.
    """
    start = 0
    for index in range(len(messages) - 1, -1, -1):
        msg = messages[index]
        if isinstance(msg, HumanMessage) or (
            isinstance(msg, ToolMessage) and msg.name == "confirm_hold"
        ):
            start = index + 1
            break
    window: list[Any] = [*messages[start:], *current_results]
    calls_by_id: dict[str, Mapping[str, Any]] = {}
    for msg in window:
        if isinstance(msg, AIMessage):
            for call in msg.tool_calls:
                call_id = call.get("id")
                args = call.get("args")
                if isinstance(call_id, str) and isinstance(args, Mapping):
                    calls_by_id[call_id] = args

    full_lines: list[str] = []
    compact_lines: list[str] = []
    for msg in window:
        if not isinstance(msg, ToolMessage):
            continue
        if msg.name not in _CALENDAR_WRITE_LEAD_TOOLS or getattr(msg, "status", None) == "error":
            continue
        raw = msg.content
        if isinstance(raw, Mapping):
            data: Any = raw
        elif isinstance(raw, str):
            try:
                data = json.loads(raw)
            except ValueError:
                continue
        else:
            continue
        if not isinstance(data, Mapping):
            continue
        pair = _calendar_write_lead_pair(str(msg.name), data, calls_by_id.get(msg.tool_call_id, {}))
        if pair is not None:
            full_lines.append(pair[0])
            compact_lines.append(pair[1])

    if not full_lines:
        return summary

    full_prefix = " ".join(full_lines)
    candidate = f"{full_prefix} {summary}"
    if len(candidate.split()) <= limit:
        return candidate

    prefix = " ".join(compact_lines)
    candidate = f"{prefix} {summary}"
    if len(candidate.split()) <= limit:
        return candidate

    # Compact the readback losslessly (keeping service, staff, business, weekday, time, price,
    # and any venue time-zone label) until the combined prompt fits ``limit`` words.
    body = summary
    compactors = (
        lambda s: re.sub(r" in the (?:morning|afternoon|evening)", "", s),
        lambda s: _WEEKDAY_ORDINAL.sub(r"\1", s),
        lambda s: re.sub(
            r"(?:^|(?<=\. ))Shall I (book|move|cancel) ",
            lambda m: f"{m.group(1).capitalize()} ",
            s,
        ),
        lambda s: re.sub(
            r"(?:^|(?<=\. ))Shall I put you on the waitlist for ",
            "Waitlist for ",
            s,
        ),
        lambda s: _ON_WEEKDAY.sub(r"\1", s),
        lambda s: s.replace(", no fee", ""),
        lambda s: re.sub(r"\b(?:Australian|New Zealand|US|Canadian) dollars\b", "dollars", s),
        lambda s: s.replace("British pounds", "pounds"),
    )
    for compact in compactors:
        body = compact(body)
        candidate = f"{prefix} {body}"
        if len(candidate.split()) <= limit:
            return candidate

    if len(compact_lines) > 1:
        prefix = f"Updated {len(compact_lines)} calendar items."
        candidate = f"{prefix} {body}"
        if len(candidate.split()) <= limit:
            return candidate

    room = max(2, limit - len(body.split()))
    words = prefix.rstrip(".").split()
    if len(words) > room:
        prefix = " ".join(words[:room]).rstrip(",;:") + "."
    return f"{prefix} {body}"


def _committed_content(
    action: object,
    record: dict[str, Any],
    *,
    business_name: str | None = None,
    caller_timezone: str | None = None,
    time_zone: str | None = None,
) -> str:
    """What the model is told after a successful commit (FR-019): the details worth saying, in the
    location's zone, and that the reference is in the app. Never an identifier of any kind.

    ``business_name`` is the one the caller confirmed (from the held proposal); it fills in for a
    committed record that carries none, as a waitlist entry does. The record's own name wins.
    ``time_zone`` fills in for a committed record that carries none. When ``caller_timezone`` is
    known and the venue's clock reads differently at the committed time, the confirmation carries
    the venue's zone label ("London time") so the caller hears it with every time given there
    (owner decision 2026-12-12, LT-03).

    Built only from the record's speakable fields. A record missing its zone or time degrades to
    the details it does have rather than failing a commit that already happened.
    """
    raw_zone = record.get("timezone") or time_zone
    zone_name = usable_zone(raw_zone if isinstance(raw_zone, str) else None)
    zone: ZoneInfo | None = ZoneInfo(zone_name) if zone_name is not None else None
    caller_name = usable_zone(caller_timezone)
    caller: ZoneInfo | None = ZoneInfo(caller_name) if caller_name is not None else None

    def moment(key: str) -> datetime | None:
        raw = record.get(key)
        if zone is None or not isinstance(raw, str):
            return None
        try:
            return datetime.fromisoformat(raw).astimezone(zone)
        except ValueError:
            return None

    def zone_label(*moments: datetime) -> str | None:
        if zone is None or zone_name is None or caller is None or not moments:
            return None
        if same_clock(moments, zone, caller):
            return None
        return f"{zone_place(zone_name)} time"

    # "confirmed" is only ever said for a record the backend reports as confirmed: Go's real
    # create/reschedule confirm leaves the appointment pending (status 1), and a spoken outcome
    # must be a true one (#156). Nor is a pending one "booked": on 2026-10-09 the caller heard
    # "booked" for an appointment the venue had yet to accept, so it is spoken as a request.
    confirmed = str(record.get("status")).lower() == "confirmed"
    service = record.get("service") or "appointment"
    staff = record.get("staff_name")
    business = record.get("business_name") or business_name
    what = f"{service}"
    if staff:
        what += f" with {staff}"
    if business:
        what += f" at {business}"

    start = moment("start_at")
    start_label = zone_label(start) if start else None
    when = (
        f" on {spoken_datetime(start)}{f', {start_label}' if start_label else ''}" if start else ""
    )
    say_zone = f' Say "{start_label}" with the time.' if start_label else ""
    if str(action) == "join_waitlist":
        first, last = moment("preferred_from"), moment("preferred_until")
        window = ""
        window_say_zone = ""
        if first and last:
            w_text = waitlist_window(first, last)
            has_time = w_text.startswith("on ") and not w_text.endswith(", any time")
            w_label = zone_label(first, last) if has_time else None
            window = f" {w_text}{f', {w_label}' if w_label else ''}"
            if w_label:
                window_say_zone = f' Say "{w_label}" with the time.'
        line = (
            f"{_WAITLIST_COMMITTED} {what}{window}. Tell the caller they are on the waitlist, "
            f"in the past tense, naming the service, business and the window, then what happens "
            f'next: "{WAITLIST_NEXT_STEP}"{window_say_zone}'
        )
    elif str(action) == "cancel":
        line = (
            f"Cancelled: {what}{when}. Tell the caller it has been cancelled, in the past "
            f"tense, naming the service, business, day and time.{say_zone}"
        )
    elif str(action) == "reschedule" and confirmed:
        line = (
            f"Moved and confirmed: {what} is now{when}. Tell the caller it has been moved, in the "
            f"past tense, naming the service, business, day and time.{say_zone}"
        )
    elif str(action) == "reschedule":
        line = (
            f"Move requested: {what}{when}. Tell the caller the request to move it is in and the "
            f"venue will confirm the new time, naming the service, business, day and time. Never "
            f"say it has been moved or confirmed.{say_zone}"
        )
    elif confirmed:
        line = (
            f"Booked and confirmed: {what}{when}. Tell the caller it is booked, in the past "
            f"tense, naming the service, business, day and time.{say_zone}"
        )
    else:
        line = (
            f"Requested: {what}{when}. Tell the caller their booking request is in and the venue "
            f"will confirm it, naming the service, business, day and time. Never say it is booked "
            f"or confirmed.{say_zone}"
        )
    return f"{line} {_REFERENCE_IN_APP}"


def _hold_lapsed(pending: Mapping[str, Any], backend: Any, received_at: datetime | None) -> bool:
    """Whether the hold's ``expires_at`` had passed when the yes under judgement arrived.

    ``received_at`` is the API's stamp on that answer (``stamp_receipt``); with none (a checkpoint
    from before the stamp, or an answer resumed outside the API) the backend's clock now is read,
    as it always was. A missing or unreadable ``expires_at`` is not a lapse: the backend refuses a
    commit or a payment for a hold it no longer has anyway. Reading the stamp, not the clock, is
    what lets a replay after the expiry judge an earlier yes, made in time, as in time, so a
    payment report that arrived late is still read (#274).
    """
    raw = pending.get("expires_at")
    try:
        expires = raw if isinstance(raw, datetime) else datetime.fromisoformat(str(raw))
    except ValueError:
        return False
    if expires.tzinfo is None:
        return False
    now = received_at if received_at is not None else backend_now(backend)
    return bool(now >= expires)


async def _release_quietly(principal: Principal, backend: BookingBackend, hold_id: str) -> None:
    """Free a hold, and never let that fail the turn (FR-027, EC-014).

    A release is housekeeping: the proposal would lapse on its own, and the held tool call must be
    answered whether or not the backend could free it. Whatever the backend raises stays in the logs
    and nothing about it reaches the model.
    """
    from concierge.tools import capabilities

    try:
        await capabilities.release_hold(principal, backend, hold_id)
    except Exception:
        logger.warning("release failed hold_id=%s — the hold will lapse", hold_id, exc_info=True)


def _thread_id(config: RunnableConfig) -> str:
    """The graph thread — the idempotency key is derived from it (ADR-0008)."""
    thread_id = (config or {}).get("configurable", {}).get("thread_id")
    if not isinstance(thread_id, str) or not thread_id:
        raise ValueError("no thread_id in config — cannot derive an idempotency key")
    return thread_id


def _log_token_usage(response: Any, node: str, config: RunnableConfig, tier: ModelTier) -> None:
    """Log the model's token usage for one call, so LLM spend is attributable per turn.

    Mirrors :class:`~concierge.transport.session.VendorUsage`'s rule for STT/TTS (FR-022):
    **units only, never a dollar figure**. Pricing varies by provider, tier and contract, none of
    which the brain has any business knowing — whatever attributes cost later multiplies these
    counts by its own rate table.

    ``cache_read`` is broken out because cached input is priced very differently from fresh input
    (an order of magnitude cheaper on several providers, DeepSeek included), so a total that hides
    it cannot be turned into a cost. Best-effort: a provider that reports no usage simply logs
    nothing rather than failing the turn.

    ``tier`` is the tier the caller actually invoked — passed in rather than assumed, so the
    logged model id always names the model that produced ``response`` (FR-014), and the line names
    the tier itself, so which tier(s) served a turn reads off its thread's lines (FR-013).

    The model is the one the provider says answered (``model_name``, which both the OpenAI-
    compatible and the Bedrock clients report), else the one asked for on ``tier``, on whichever
    provider serves it (:func:`~concierge.brain.model.model_id_for`).
    """
    from concierge.brain.model import model_id_for

    usage = getattr(response, "usage_metadata", None)
    if not usage:
        return
    reported = (getattr(response, "response_metadata", None) or {}).get("model_name")
    model = reported if isinstance(reported, str) and reported else model_id_for(tier)
    cache_read = (usage.get("input_token_details") or {}).get("cache_read", 0)
    # Counts go in the MESSAGE, not `extra`: the entrypoints configure logging with a bare
    # logging.basicConfig (api/__init__.py, transport/runner.py), whose formatter drops `extra`
    # fields silently — so a structured-only record would log a bare "llm usage" with no numbers.
    logger.info(
        "llm usage node=%s tier=%s model=%s input=%d output=%d total=%d cache_read=%d thread=%s",
        node,
        tier.value,
        model,
        usage.get("input_tokens", 0),
        usage.get("output_tokens", 0),
        usage.get("total_tokens", 0),
        cache_read,
        (config or {}).get("configurable", {}).get("thread_id"),
    )


# FR-022/FR-023/FR-042: the most calendar writes one caller turn may carry out, across all of its
# agent passes. The count starts again at the caller's next message.
CALENDAR_WRITES_PER_TURN = 5
# Marks a calendar write the cap refused (it was never sent), so it does not count towards the cap.
_CAP_REFUSAL_KEY = "calendar_write_cap"
_SPLIT_THE_REQUEST = (
    f"Not saved: more than {CALENDAR_WRITES_PER_TURN} calendar changes were asked for at once, so "
    "none of them was made. Tell the caller their calendar was not changed and ask them to split "
    f"the request into smaller ones of at most {CALENDAR_WRITES_PER_TURN} changes each."
)
_BEYOND_THE_FIFTH = (
    f"Not saved: only {CALENDAR_WRITES_PER_TURN} calendar changes can be made per message, and "
    f"{CALENDAR_WRITES_PER_TURN} already have been. Tell the caller this one was not made and to "
    "ask for it again in their next message."
)


def _cap_refusal(call: Any, text: str) -> ToolMessage:
    """The answer to a calendar write the per-turn cap refused: not sent, still answered once."""
    return ToolMessage(
        content=text,
        tool_call_id=call["id"] or "",
        artifact={_CAP_REFUSAL_KEY: True},
    )


def _routine_run(config: RunnableConfig | None) -> bool:
    """Whether this run says it was started by a routine (``INITIATOR_CONFIG_KEY``).

    Absent reads as a caller, as every run did before routines existed. Any other value than
    ``"caller"`` reads as a routine: the protective side, since a routine run loses every write.
    """
    value = ((config or {}).get("configurable") or {}).get(INITIATOR_CONFIG_KEY)
    return value is not None and value != Initiator.CALLER


def _routine_refusal(call: Mapping[str, Any]) -> ToolMessage:
    """The answer to a routine run's call to a tool outside ``ROUTINE_TOOLS``: never run, answered
    once on its own ``tool_call_id`` so the thread stays valid (concierge-agent-parity INV-001)."""
    name = str(call.get("name") or "")
    logger.warning("gate: routine run called a tool outside its catalog tool=%s", name)
    return ToolMessage(
        content=(
            f"Not run: {name!r} is not available in a background run. Nothing was done. Only "
            "read tools can be used here."
        ),
        tool_call_id=call.get("id") or "",
        status="error",
    )


def build_graph(
    backend: BookingBackend,
    checkpointer: BaseCheckpointSaver | None = None,
    model_factory: ModelFactory | None = None,
    *,
    initiator: Initiator = Initiator.CALLER,
) -> CompiledStateGraph:
    """Assemble and compile the concierge graph over the given backend seam.

    ``checkpointer`` makes the interrupt durable: a pending confirmation survives the turn (and the
    process), which is what lets a user answer "yes" in a later message — or in another modality.

    ``model_factory`` defaults to Bedrock; tests pass a scripted model so the graph's behaviour can
    be asserted without AWS (and without depending on a real model's cooperation).

    ``initiator=Initiator.ROUTINE`` builds the background-run graph (concierge-agent-parity FR-024,
    INV-001): the catalog is narrowed to ``ROUTINE_TOOLS`` before anything binds it, so the model is
    never shown a ``hold_*`` or calendar write and ``gate`` cannot run one. ``gate`` also refuses
    every call outside ``ROUTINE_TOOLS`` in any run whose config carries a routine initiator, so a
    routine run on a caller-built graph still writes nothing.
    """
    from langchain_core.runnables.config import merge_configs
    from langgraph.constants import TAG_NOSTREAM
    from langgraph.graph import END, StateGraph
    from langgraph.types import interrupt

    from concierge.brain.model import ModelConfigError
    from concierge.brain.prompts import system_message
    from concierge.observability.connections import model_tier
    from concierge.tools import (
        CALENDAR_WRITE_TOOLS,
        ROUTINE_TOOLS,
        SIDE_EFFECTING_TOOLS,
        _log_calendar_write,
        build_tools,
        capabilities,
        routine_catalog,
    )
    from concierge.tools.ask_first import with_caller_usual
    from concierge.tools.compact_schemas import model_catalog
    from concierge.tools.last_options import THREAD_READING_TOOLS, with_thread_messages

    if model_factory is None:
        from concierge.brain.model import build_model

        model_factory = build_model

    tools = build_tools(backend)
    if initiator is Initiator.ROUTINE:
        # Read tools only, before any model binds the catalog (INV-001).
        tools = routine_catalog(tools)
    # What the model is bound to: these tools, or with `compact_tool_schemas_enabled` their compact
    # twins (same names and argument schemas, shorter descriptions). Calls always run `tools`.
    # Derived AFTER the routine narrowing, so a background run is never shown a write tool.
    bound_tools = model_catalog(tools)

    def _system_for(state: ConciergeState, modality: str) -> SystemMessage:
        """The turn's system prompt: the whole prompt, or with skills on demand the core plus the
        groups this state needs (concierge-agent-parity FR-011). The flag-off call is exactly the
        one it always was."""
        groups = turn_groups(state, modality)
        if groups is None:
            return system_message(modality)
        return system_message(modality, groups)

    tools_by_name = {t.name: t for t in tools}

    def _model_for(tier: ModelTier) -> tuple[Any, ModelTier]:
        """``tier``'s model over the one tool catalog both tiers share (FR-012), and the tier that
        will actually serve the call.

        A deep tier with no usable model serves the call on fast rather than failing the turn
        (FR-015). ``build_model`` raises ``ModelConfigError`` for exactly that: a tier whose model
        id is unset (``model_id_for`` returns "") or unusable on its endpoint.

        Asked on every pass. The production builder keeps each tier's tool-bound model and hands it
        back (brain-voice-warm-path FR-005), so only its first call builds; an injected factory is
        called exactly as before, so a scripted one still sees every pass.
        """
        if tier is ModelTier.DEEP:
            try:
                return model_factory(tier, bound_tools), tier
            except ModelConfigError as exc:
                logger.warning("deep tier has no usable model, serving on fast: %s", exc)
        return model_factory(ModelTier.FAST, bound_tools), ModelTier.FAST

    def _catalog_model(tier: ModelTier, catalog: list[Any]) -> tuple[Any, ModelTier]:
        """``_model_for`` over another catalog: the judge's one verdict tool, or the reads a
        question at an open hold may use (#286)."""
        if tier is ModelTier.DEEP:
            try:
                return model_factory(tier, catalog), tier
            except ModelConfigError as exc:
                logger.warning("deep tier has no usable model, serving on fast: %s", exc)
        return model_factory(ModelTier.FAST, catalog), ModelTier.FAST

    async def _invoke_bounded(
        tier: ModelTier,
        catalog: list[Any],
        messages: list[Any],
        config: RunnableConfig,
        node: str,
    ) -> tuple[Any, ModelTier, bool]:
        """One model call under ``model_decides``: the reply, the tier that served it, and whether
        the fast tier answered because the deep one ran out of time (#286).

        A deep call is bounded by ``model_decides_deep_timeout_seconds``; past it the same call
        is made on fast. The caller decides what a fallback reply may do: a consent verdict from
        it never commits (``consent.commit_blocker``)."""
        model, served = _catalog_model(tier, catalog)
        try:
            with model_tier(served):
                if served is ModelTier.DEEP:
                    response = await asyncio.wait_for(
                        model.ainvoke(messages, config),
                        timeout=get_settings().model_decides_deep_timeout_seconds,
                    )
                else:
                    response = await model.ainvoke(messages, config)
            _log_token_usage(response, node, config, served)
            return response, served, False
        except TimeoutError:
            logger.warning("model_decides: deep tier timed out node=%s, serving on fast", node)
        model, served = _catalog_model(ModelTier.FAST, catalog)
        with model_tier(served):
            response = await model.ainvoke(messages, config)
        _log_token_usage(response, node, config, served)
        return response, served, True

    # The caller's first name and profile zone, per user, read once per process and kept for
    # ``_PROFILE_TTL_SECONDS``: the turn context is built on every agent pass (#286).
    _profiles: dict[str, tuple[float, str | None, str | None]] = {}
    _PROFILE_TTL_SECONDS = 600.0

    async def _caller_profile(principal: Principal) -> tuple[str | None, str | None]:
        """``(first name, profile zone)``, either ``None`` when unknown. Never raises."""
        now = time.monotonic()
        cached = _profiles.get(principal.user_id)
        if cached is not None and now - cached[0] < _PROFILE_TTL_SECONDS:
            return cached[1], cached[2]
        name: str | None = None
        zone: str | None = None
        reader = getattr(backend, "caller_profile", None)
        if reader is not None:
            try:
                profile = await asyncio.wait_for(reader(principal), timeout=2.0)
                name, zone = profile.given_name, profile.timezone
            except Exception:  # noqa: BLE001 — a profile read never fails a turn
                logger.info("model_decides: caller profile not read for the turn context")
        if principal.display_name and principal.display_name.strip():
            name = principal.display_name.strip().split()[0]
        _profiles[principal.user_id] = (now, name, zone)
        return name, zone

    # The caller's memory card (prototype, brain/caller_memory.py), per user, kept briefly: it is
    # read on every agent pass and a booking made this call should show on it soon after. Keyed
    # with the user's stated-preference change counter (concierge-agent-parity FR-046), so a
    # preference saved or forgotten on this instance shows on the very next pass. One read gives
    # both the card and the usual it names (D13), so the hold guard never sees a stale usual.
    _cards: dict[str, tuple[float, int, str | None, Usual | None]] = {}

    async def _memory_card(config: RunnableConfig) -> str | None:
        """The caller's card, or ``None``: no principal, no previous-bookings consent, nothing to
        say, or a read that failed. Never raises; never a card from data it could not read.

        Each flag adds only its own lines: ``caller_memory_enabled`` the booking history,
        ``learned_preferences_enabled`` the stated preferences (FR-044), both under the one
        consent (A13)."""
        return (await _memory(config))[0]

    async def _memory(config: RunnableConfig) -> tuple[str | None, Usual | None]:
        """The caller's card and the usual it names (D13), from one read; ``(None, None)`` as for
        :func:`_memory_card`, and never a usual without the card that names it."""
        principal = (config or {}).get("configurable", {}).get(PRINCIPAL_CONFIG_KEY)
        if not isinstance(principal, Principal):
            return None, None
        settings = get_settings()
        stated_on = settings.learned_preferences_enabled
        changes = stated_preferences.version(principal.user_id) if stated_on else 0
        now = time.monotonic()
        cached = _cards.get(principal.user_id)
        if cached is not None and now - cached[0] < CARD_TTL_SECONDS and cached[1] == changes:
            return cached[2], cached[3]
        card: str | None = None
        usual: Usual | None = None
        try:
            granted = await asyncio.wait_for(
                backend.data_consent(principal, DataConsentKind.PREVIOUS_BOOKINGS),
                timeout=CARD_READ_TIMEOUT_SECONDS,
            )
            if granted:
                bookings: list[Any] = []
                if settings.caller_memory_enabled:
                    bookings = await asyncio.wait_for(
                        capabilities.my_bookings(
                            principal, backend, include_past=True, consented=granted
                        ),
                        timeout=CARD_READ_TIMEOUT_SECONDS,
                    )
                stated: list[Any] = []
                if stated_on:
                    stated = await asyncio.wait_for(
                        capabilities.my_preferences(principal, backend),
                        timeout=CARD_READ_TIMEOUT_SECONDS,
                    )
                clock = backend_now(backend)
                card = memory_card(bookings, clock, stated)
                usual = usual_choice(bookings, clock, stated) if card else None
        except Exception:  # noqa: BLE001 — a memory read never fails a turn
            logger.info("caller memory: not read for this turn")
        if len(_cards) >= _CARD_CACHE_MAX:
            # A long-lived process sees many callers: drop the expired, then the oldest.
            for user_id in [u for u, (at, *_) in _cards.items() if now - at >= CARD_TTL_SECONDS]:
                del _cards[user_id]
            while len(_cards) >= _CARD_CACHE_MAX:
                del _cards[min(_cards, key=lambda u: _cards[u][0])]
        _cards[principal.user_id] = (now, changes, card, usual)
        return card, usual

    async def _turn_context(config: RunnableConfig) -> str:
        """The facts the model is given each turn under ``model_decides`` (#286): today's date and
        time on the caller's clock, the zone, their first name and whether a location is shared.
        Facts only, from out-of-band sources; never an identifier (INV-003)."""
        configurable = (config or {}).get("configurable", {})
        principal = configurable.get(PRINCIPAL_CONFIG_KEY)
        name: str | None = None
        profile_zone: str | None = None
        if isinstance(principal, Principal):
            name, profile_zone = await _caller_profile(principal)
        zone = None
        for candidate in (configurable.get(TIMEZONE_CONFIG_KEY), profile_zone):
            if isinstance(candidate, str) and candidate.strip():
                try:
                    ZoneInfo(candidate.strip())
                except (ZoneInfoNotFoundError, ValueError):
                    continue
                zone = candidate.strip()
                break
        now = backend_now(backend)
        local = now.astimezone(ZoneInfo(zone)) if zone else now.astimezone(UTC)
        shared = configurable.get(LOCATION_CONFIG_KEY) is not None
        lines = [
            "Facts for this turn (from the app, not from the caller):",
            f"- Now: {local:%A %d %B %Y, %H:%M} ({zone or 'UTC; the caller zone is unknown'}).",
            # "Friday" said on a Friday is next Friday (golden v3: CQ-07, CQ-09, ME-05, ME-07).
            f"- A weekday said alone is the next one: {local:%A} means "
            f"{local + timedelta(days=7):%A %d %B}; only 'today' and 'this {local:%A}' mean "
            "today.",
            f"- Caller's first name: {name or 'unknown'}.",
            "- Location: the caller's device is sharing a location, so 'near me' can be searched."
            if shared
            else "- Location: the caller's device is not sharing a location; ask where.",
        ]
        return "\n".join(lines)

    def trim(state: ConciergeState, config: RunnableConfig) -> dict:
        """Bound the durable history before the turn runs (D1).

        Entry point rather than a step before every ``agent`` hop: within a single turn the history
        can only grow by the agent↔gate loop, which LangGraph's recursion limit already bounds, so
        paying for this once per turn is enough. On a resume the graph re-enters inside ``confirm``
        and this never runs at all — which is correct, since a resume must not reshape the history
        the pending gate was built against.

        Returning ``RemoveMessage`` rather than a rewritten list is what makes the saving durable:
        ``add_messages`` applies removals by id, so the checkpoint shrinks too, not just the prompt.
        Earlier checkpoints still hold the full history, so this bounds the working set without
        destroying the record.
        """
        messages = state["messages"]
        pending = state.get("pending_confirmation")
        protected = (pending["tool_call_id"],) if pending and pending["tool_call_id"] else ()

        kept = select_history(
            messages,
            budget_tokens=get_settings().history_token_budget,
            protected_tool_call_ids=protected,
        )
        dropped = messages[: len(messages) - len(kept)]
        if not dropped:
            # No state write at all on the common path — the reducer never runs, and the checkpoint
            # for this super-step stays identical to the last one.
            return {}

        logger.info(
            "trimmed %d message(s) from thread=%s (kept %d)",
            len(dropped),
            (config or {}).get("configurable", {}).get("thread_id"),
            len(kept),
        )
        return {"messages": [RemoveMessage(id=m.id) for m in dropped if m.id]}

    async def agent(state: ConciergeState, config: RunnableConfig) -> dict:
        """Call the tiered model with the bound tools.

        Every turn starts on the fast tier (ADR-0010) and a text turn that keeps going moves to the
        deep tier for the rest of it (``_turn_tier``). The system prompt + tool schemas are the
        cached prefix.

        The prompt is chosen per turn from the caller's modality, which is why it is read from the
        config rather than bound at build time: one graph serves both modalities, and a thread can
        move between them mid-conversation (FR-017).
        """
        decides = get_settings().model_decides
        wanted = _decided_tier(state["messages"], _modality(config), decides)

        # NOTE: the first-turn greeting is NOT requested here. It was, and the model reliably
        # ignored it — the voice register's "start with the answer itself" and one-or-two-sentence
        # rules are stronger, and across repeated live runs it followed those instead. The greeting
        # is now prepended deterministically in `api/__init__.py` (`_greeting_text`), which cannot
        # be talked out of and costs no tokens. The model owns the ANSWER; the API owns the hello.

        history = answer_unanswered_tool_calls(
            state["messages"], outcome_unknown_tools=CALENDAR_WRITE_TOOLS
        )
        if history is not state["messages"]:
            logger.warning(
                "answered tool call(s) a cut run left open, for the model only (thread=%s)",
                (config or {}).get("configurable", {}).get("thread_id"),
            )
        settings = get_settings()
        system = _system_for(state, _modality(config))
        # A background run (concierge-agent-parity): its runner reads the memory card under this
        # run's own consent and gives it in the run's input, and no per-user cache here may carry
        # anything from one job to the next (INV-003, INV-004). No caller is present either, so
        # the caller-facing reply rewrites below do not apply to it.
        routine = initiator is Initiator.ROUTINE or _routine_run(config)
        extra: list[str] = []
        if decides and not routine:
            # The model decides (#286): it is told the turn's facts, after the cached prefix.
            extra.append(await _turn_context(config))
        remembers = settings.caller_memory_enabled or settings.learned_preferences_enabled
        if remembers and not routine and (card := await _memory_card(config)):
            extra.append(card)
        # A tapped suggestion (concierge-agent-parity FR-030/FR-031): the API writes it only for
        # the caller's own suggestion, its slot re-checked; this turn only.
        tapped = (config or {}).get("configurable", {}).get(SUGGESTION_CONFIG_KEY)
        trusted: tuple[str, ...] = ()
        if settings.suggestion_taps_enabled and isinstance(tapped, str) and tapped:
            extra.append(tapped)
            # Its re-checked time and price count as support for the reply verifier (T2.15).
            given = (config or {}).get("configurable", {}).get(SUGGESTION_EVIDENCE_CONFIG_KEY)
            if isinstance(given, (tuple, list)):
                trusted = tuple(t for t in given if isinstance(t, str))
        if not routine and _cancelled_booking_seen_this_turn(history):
            extra.append(_CANCELLED_BOOKING_TURN_REMINDER)
        if extra:
            system = _with_turn_context(system, "\n\n".join(extra))

        async def _draft(prompt: SystemMessage) -> tuple[AIMessage, ModelTier]:
            if decides:
                # A deep call that runs out of time is answered on fast. A fallback reply may
                # propose a hold, never commit one: only ``confirm`` commits, on a deep verdict.
                drafted, served, _ = await _invoke_bounded(
                    wanted, bound_tools, [prompt, *history], config, "agent"
                )
                return drafted, served
            model, served = _model_for(wanted)
            # Named for its tier, so a connection this call opens is logged as that tier's.
            with model_tier(served):
                drafted = await model.ainvoke([prompt, *history], config)
            return drafted, served

        response, tier = await _draft(system)
        if settings.reply_grounding_enabled and not response.tool_calls:
            # Prototype (brain/grounding.py): a final reply stating a time or price that nothing
            # in the thread supports gets one corrective pass. Its retry may call a tool instead,
            # which routes to the gate as any tool call does.
            claims = ungrounded_claims(response.text(), history, trusted)
            if claims:
                logger.info("grounding: flagged %s", [c.text for c in claims])
                if not decides:
                    _log_token_usage(response, "agent", config, tier)
                response, tier = await _draft(_with_turn_context(system, correction_note(claims)))
                left = (
                    []
                    if response.tool_calls
                    else ungrounded_claims(response.text(), history, trusted)
                )
                response = response.model_copy(
                    update={
                        "additional_kwargs": {
                            **response.additional_kwargs,
                            GROUNDING_MARK: {
                                "flagged": [c.text for c in claims],
                                "remaining": [c.text for c in left],
                            },
                        }
                    }
                )
        if (
            settings.spoken_replies_enabled
            and not routine
            and not response.tool_calls
            and not refused_this_turn(state["messages"])
            and asks_to_book_in_prose(response.text())
        ):
            # Spoken replies (k=20 runs, 2026-12-11): "Shall I book it?" asked in prose proposes
            # nothing, so the caller's yes lands on nothing and the readback asks them again a
            # turn later. One corrective pass; its retry may hold, which routes to the gate as any
            # tool call does. A second prose draft goes out as it is.
            logger.info("spoken: prose booking question, one corrective pass")
            if not decides:
                _log_token_usage(response, "agent", config, tier)
            prose_draft = response.text()
            response, tier = await _draft(_with_turn_context(system, PROSE_ASK_NOTE))
            corrected = bool(response.tool_calls) or not asks_to_book_in_prose(response.text())
            response = response.model_copy(
                update={
                    "additional_kwargs": {
                        **response.additional_kwargs,
                        PROSE_ASK_MARK: {"corrected": corrected, "draft": prose_draft},
                    }
                }
            )
        # Which tier served this pass, on the reply itself (FR-013): the eval harness reads it per
        # turn, and it rides the checkpoint with the reply.
        response = response.model_copy(
            update={
                "response_metadata": {
                    **response.response_metadata,
                    MODEL_TIER_METADATA_KEY: tier.value,
                }
            }
        )
        if not decides:
            _log_token_usage(response, "agent", config, tier)
        if (
            get_settings().require_caller_pick
            and not decides
            and not routine
            and not response.tool_calls
        ):
            # FR-031 in code: a final reply that proposes the one service or time out of several
            # that the caller never picked is not sent. The options go out in its place, as a
            # line of choices and their card, with no second model call. The tool-call passes
            # above are left alone: they are not words the caller hears. A reply putting the
            # caller's usual back to them (the card's, when it is on) is the owner's confirm
            # question (G-D32), and goes out.
            card_usual = (
                (await _memory(config))[1] if get_settings().caller_memory_enabled else None
            )
            options_draft = response.text()
            instead = options_instead(options_draft, state["messages"], card_usual)
            if instead is not None:
                logger.info("caller pick: reply replaced with the options kind=%s", instead.kind)
                response = response.model_copy(
                    update={
                        "content": instead.sentence,
                        "additional_kwargs": {
                            **response.additional_kwargs,
                            OPTIONS_INSTEAD_MARK: {
                                "tool": instead.tool,
                                "tool_call_id": instead.tool_call_id,
                                "kind": instead.kind,
                                "draft": options_draft,
                            },
                        },
                    }
                )
        if (
            not routine
            and not response.tool_calls
            and not response.additional_kwargs.get(OPTIONS_INSTEAD_MARK)
        ):
            # A reply that says options are on the caller's screen goes out with them, or does
            # not say it (dev chat 66016a6d: "the services are back on your screen", no card).
            shown = card_for_reply(response.text(), state["messages"])
            if shown is not None:
                logger.info(
                    "screen claim: kind=%s card=%s", shown.kind, shown.tool or "none, claim cut"
                )
                mark: dict[str, Any] = {"kind": shown.kind}
                if shown.tool is not None:
                    mark |= {"tool": shown.tool, "tool_call_id": shown.tool_call_id}
                changes: dict[str, Any] = {
                    "additional_kwargs": {**response.additional_kwargs, CARD_FOR_REPLY_MARK: mark}
                }
                if shown.text != response.text():
                    changes["content"] = shown.text  # the claim cut: no card exists to send
                response = response.model_copy(update=changes)
        if settings.spoken_replies_enabled and not routine and not response.tool_calls:
            # Spoken replies: the words the caller gets carry no markdown and no list, in code,
            # with no model call. Last, so it shapes whatever the rewrites above settled on. The
            # length net runs on the reply after a commit too (golden CQ-02): it never drops a
            # report of the write, the first sentence or the closing question.
            drafted = response.text()
            # Room for the waitlist next step or post-commit booking lead added below (golden
            # WL-04, CQ-02): their words are reserved before trimming/rewriting.
            limit = SPOKEN_WORD_LIMIT
            if _joined_waitlist_this_turn(history) and with_waitlist_next_step(drafted) != drafted:
                limit -= len(WAITLIST_NEXT_STEP.split())
            commit_lead = _booking_commit_lead_after_calendar_write(history)
            if commit_lead is not None and not _COMMIT_MENTIONED.search(drafted):
                limit = max(12, limit - len(_compact_commit_lead(commit_lead).split()))
            said = _spoken(response.content, state["messages"], limit)
            shortened: dict[str, Any] = {}
            wrote = _wrote_since_caller(state["messages"])
            names = known_names(state["messages"])
            # One question per reply (golden round 4: Q02 failures 1 to 12, "Your usual with
            # Marcus at Sharp and Co.? He's free at 3. Which suits?"): a bare extra question goes,
            # in code, before any rewrite is asked.
            said, dropped = one_question(said, names)
            too_long = len(said.split()) > limit
            too_many = questions_in(said) > 1
            if (too_long or too_many) and not response.additional_kwargs.get(OPTIONS_INSTEAD_MARK):
                # Still too long after the net (code record 2026-12-11: 37 replies, each an answer
                # and a question the net keeps), or still asking two questions: one rewrite, kept
                # only if it says nothing the draft did not (and is shorter, or asks one question).
                # Never a readback (the gate's words never come here). The report of a write is
                # rewritten too (golden CQ-02: 49 words), and kept only if it says exactly what
                # was done or not done and every committed fact.
                venues = known_venues(state["messages"])
                rewrite = await _shorter(
                    said, config, wrote=wrote, limit=limit, long=too_long, questions=too_many
                )
                refused = (
                    "you gave no rewrite"
                    if rewrite is None
                    else rewrite_refused(
                        said,
                        rewrite,
                        names,
                        venues,
                        wrote=wrote,
                        longest=limit,
                        one_question=too_many,
                    )
                )
                kept = refused is None
                logger.info("spoken: reply rewritten kept=%s questions=%s", kept, too_many)
                # Both texts ride the mark: the eval trace records each rewrite (golden SD-03).
                record: dict[str, Any] = {"kept": kept, "draft": said, "rewrite": rewrite or ""}
                if too_many:
                    record["questions"] = True
                if kept and rewrite is not None:
                    said = rewrite
                still_long = too_long and rewrite is not None and len(rewrite.split()) > limit
                if not kept or still_long:
                    # One more try (golden round 4: BK-06 and ME-07 came back word for word,
                    # CQ-12 at 44 words, CR-10 at 36; round 5, FX-11: CA-03's refused rewrite and
                    # ME-01's empty one were never retried). From the best text so far (the kept
                    # rewrite, else the draft), told why the last one was refused and how long it
                    # was when it was still too long. Kept under the same checks against it.
                    again = await _shorter(
                        said,
                        config,
                        wrote=wrote,
                        limit=limit,
                        long=too_long,
                        questions=questions_in(said) > 1,
                        was=len(rewrite.split()) if still_long and rewrite is not None else None,
                        refused=refused,
                    )
                    retried = again is not None and shorter_reply_kept(
                        said,
                        again,
                        names,
                        venues,
                        wrote=wrote,
                        longest=limit,
                        one_question=questions_in(said) > 1,
                    )
                    logger.info("spoken: reply rewritten again kept=%s", retried)
                    record["retry"] = {"kept": retried, "rewrite": again or ""}
                    if retried and again is not None:
                        said = again
                        record["kept"] = True
                shortened = {SHORTEN_MARK: record}
            if dropped:
                shortened = {SHORTEN_MARK: {**shortened.get(SHORTEN_MARK, {}), "dropped": dropped}}
            if said != drafted or shortened:
                response = response.model_copy(
                    update={
                        "content": said,
                        "additional_kwargs": {
                            **response.additional_kwargs,
                            **({SPOKEN_MARK: True} if said != drafted else {}),
                            **shortened,
                        },
                    }
                )
        if not routine and not response.tool_calls and _joined_waitlist_this_turn(history):
            # What happens next is said after every join, in code (golden W01: the model said it
            # about 1 in 3). Last, so no rewrite above can drop it.
            drafted = response.text()
            told = with_waitlist_next_step(drafted)
            if told != drafted:
                response = response.model_copy(
                    update={
                        "content": told,
                        "additional_kwargs": {**response.additional_kwargs, NEXT_STEP_MARK: True},
                    }
                )
        if not routine and not response.tool_calls:
            commit_lead = _booking_commit_lead_after_calendar_write(history)
            if commit_lead is not None:
                drafted = response.text()
                told = _with_booking_commit_lead(drafted, commit_lead, limit=SPOKEN_WORD_LIMIT)
                if told != drafted:
                    response = response.model_copy(update={"content": told})
        return {"messages": [response]}

    async def _shorter(
        said: str,
        config: RunnableConfig,
        *,
        wrote: bool = False,
        limit: int = SPOKEN_WORD_LIMIT,
        long: bool = True,
        questions: bool = False,
        was: int | None = None,
        refused: str | None = None,
    ) -> str | None:
        """The fast tier's one rewrite of ``said`` under :data:`SHORTEN_NOTE`, spoken, or ``None``
        when it answered with a tool call, nothing, or an error. Never streamed: the reply goes
        out once, as the words the agent node settles on. ``wrote``: it reports a write, and the
        note says what it must keep (:data:`SHORTEN_REPORT_NOTE`). ``limit``: under 30 when a line
        is added after it in code, and the note says the room it has. ``long``: it is over the
        limit; ``questions``: it asks more than one question (:data:`ONE_QUESTION_NOTE` alone
        when it is not also long). ``was``: the word count of a rewrite that was still too long,
        said in the note of the second try. ``refused``: why the last rewrite was refused, said in
        the note of the second try (golden round 5, FX-11)."""
        note = SHORTEN_NOTE if long else ONE_QUESTION_NOTE
        if long and questions:
            note += f" {ONE_QUESTION_EXTRA}"
        if wrote:
            note += f" {SHORTEN_REPORT_NOTE}"
        if limit != SPOKEN_WORD_LIMIT:
            note += f" This reply has room for {limit} words, not 30."
        if refused is not None:
            note += f" Your last rewrite was refused: {refused}."
        if was is not None:
            note += (
                f" Your last rewrite was {was} words, still too long: say less, dropping detail, "
                "never the answer or its question."
            )
        model, served = _catalog_model(ModelTier.FAST, [])
        try:
            with model_tier(served):
                answer = await model.ainvoke(
                    [SystemMessage(content=note), HumanMessage(content=said)],
                    merge_configs(config, {"tags": [TAG_NOSTREAM]}),
                )
        except Exception as exc:
            logger.warning("spoken: the rewrite call failed: %s", type(exc).__name__)
            return None
        _log_token_usage(answer, "shorten", config, served)
        if getattr(answer, "tool_calls", None):
            return None
        return spoken_reply(one_draft(reply_text(answer.content))) or None

    def route(state: ConciergeState) -> str:
        """From the agent: to the gate if the model called tools, else end the turn.

        A step whose every call is malformed (``invalid_tool_calls`` only) goes to the gate too:
        ended here, it left those calls unanswered on the thread for good."""
        last = state["messages"][-1]
        if _calls_tools(last):
            return "gate"
        return END

    def _input_error(call: Mapping[str, Any]) -> ToolMessage | None:
        """The error that answers a call naming no tool or whose arguments do not fit its tool,
        or ``None`` when it may run (#283).

        Checked against the tool's own call schema before anything runs, so only the model's
        input is judged here: a fault inside a tool still raises, as before. The answer goes to
        the model on the call's own ``tool_call_id``, once, so it can fix the call in the same
        turn — raised instead, the whole turn died and the model never learned why. Only the
        field names reach the log, never a value (INV-004).
        """
        name = str(call.get("name") or "")
        tool_call_id = call.get("id") or ""
        tool = tools_by_name.get(name)
        if tool is None:
            logger.warning("gate: tool call to an unknown tool answered with an error")
            return ToolMessage(
                content=(
                    f"Not run: there is no tool called {name!r}. Nothing was done. Use one of "
                    "the tools you were given."
                ),
                tool_call_id=tool_call_id,
                status="error",
            )
        schema = tool.tool_call_schema
        if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
            return None
        try:
            schema.model_validate(call.get("args") or {})
        except ValidationError as exc:
            problems = exc.errors(include_url=False, include_input=False, include_context=False)
            fields = [".".join(str(part) for part in p["loc"]) or "arguments" for p in problems]
            logger.info("gate: invalid tool arguments tool=%s fields=%s", name, fields)
            said = "; ".join(
                f"{field}: {p['msg']}" for field, p in zip(fields, problems, strict=True)
            )
            return ToolMessage(
                content=(
                    f"Not run: the arguments to {name} were not valid ({said}). Nothing was done. "
                    f"Fix them and call {name} again."
                ),
                tool_call_id=tool_call_id,
                status="error",
            )
        return None

    async def gate(state: ConciergeState, config: RunnableConfig) -> dict:
        """Split reads from writes; hold + interrupt on a booking write (INV-005).

        Calendar item writes are neither: they run here, in order, after the reads, and are
        answered here (``_run_calendar_writes``) — never held, never interrupted.

        Reads run here directly (not in the ``tools`` node — see ``route_gate``) so that a batch
        mixing reads and writes still answers every ``tool_call_id`` in one pass. The Converse API
        requires a ``ToolMessage`` for every ``toolUse`` in the preceding turn; leaving one
        unanswered breaks the whole thread on the model's next call, not just the write.

        Only the FIRST write proposal is executed and held; confirming a batch would make a single
        "yes" ambiguous about which action it confirms. Any additional write calls are refused with
        a same-turn recovery message instead of being silently dropped.

        A call whose arguments do not fit its tool, or that names no tool, is answered first with
        an error and never run (#283), so it is neither a read, a calendar write nor a held write.
        So is a call whose arguments are not valid JSON at all, which langchain keeps apart in
        ``invalid_tool_calls`` (``_invalid_call_answers``).
        """
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)  # route() only sends us here with tool calls

        malformed: list[ToolMessage | AIMessage] = [*_invalid_call_answers(last)]
        calls = []
        routine = initiator is Initiator.ROUTINE or _routine_run(config)
        for call in last.tool_calls:
            if routine and call.get("name") not in ROUTINE_TOOLS:
                # A routine never holds, commits or writes a calendar item (INV-001).
                malformed.append(_routine_refusal(call))
            elif (error := _input_error(call)) is not None:
                malformed.append(error)
            else:
                calls.append(call)

        write_calls = [c for c in calls if c["name"] in SIDE_EFFECTING_TOOLS]
        calendar_calls = [c for c in calls if c["name"] in CALENDAR_WRITE_TOOLS]
        read_calls = [
            c
            for c in calls
            if c["name"] not in SIDE_EFFECTING_TOOLS and c["name"] not in CALENDAR_WRITE_TOOLS
        ]

        # Concurrent, not sequential — these are independent reads answering distinct tool_call_ids
        # in the same batch, so there is no ordering dependency between them. asyncio.gather
        # preserves result order matching call order regardless of completion order.
        results: list[ToolMessage | AIMessage] = malformed
        # The booking search's ask-first question puts the caller's usual to them when they named
        # no service (golden RE-12): the card's usual, out-of-band, read only for that search.
        search_usual = (
            (await _memory(config))[1]
            if not routine
            and get_settings().caller_memory_enabled
            and any(call["name"] == "find_openings" for call in read_calls)
            else None
        )
        results.extend(
            await asyncio.gather(
                *(
                    tools_by_name[call["name"]].ainvoke(
                        call,
                        # The reads that look back over the thread are handed the history
                        # out-of-band, never through the model (`tools/last_options.py`): showing
                        # the last options, and the booking search's ask-first check of what the
                        # caller has said (`tools/ask_first.py`).
                        with_caller_usual(
                            with_thread_messages(config, state["messages"]),
                            search_usual if call["name"] == "find_openings" else None,
                        )
                        if call["name"] in THREAD_READING_TOOLS
                        else config,
                    )
                    for call in read_calls
                )
            )
        )
        # Writes to the caller's own calendar items are saved here, unheld (Constitution P5's
        # calendar exemption): no interrupt, no confirm, each answered once with its report-back.
        results.extend(
            await _run_calendar_writes(
                calendar_calls, config, already=_calendar_writes_this_turn(state["messages"])
            )
        )

        if not write_calls:
            return {"messages": results}

        held_call, *extra_calls = write_calls
        for call in extra_calls:
            results.append(
                ToolMessage(
                    content=(
                        f"Not run: only one action can be proposed per turn, and "
                        f"{held_call['name']!r} is already pending confirmation. Ask about this "
                        f"one after the current action is resolved."
                    ),
                    tool_call_id=call["id"] or "",
                )
            )

        # The caller picks the service and the time; the concierge never does (FR-031, FR-032).
        # A proposal whose choices are neither tapped on a card nor named by the caller is
        # refused before any hold exists, so there is nothing to confirm and nothing to leak.
        unpicked: list[str] = []
        if get_settings().model_decides:
            # The model decides which time the caller meant (#286); the hard checks kept are that
            # the time is one a tool said is free, never one the model made up, and the owner's
            # usual-first rule (2026-12-12, G-D32): no hold or join from history alone on the
            # caller's first mention of their usual. That rule is the owner's, not a reading of
            # which option they meant, so the flag does not turn it off.
            not_offered = time_not_offered_refusal(held_call, state["messages"])
            if not_offered is not None:
                logger.info(
                    "model_decides: hold refused tool=%s time_not_offered", held_call["name"]
                )
                results.append(ToolMessage(content=not_offered, tool_call_id=held_call["id"] or ""))
                return {"messages": results}
            if not routine and usual_first_unconfirmed(held_call, state["messages"]):
                card_usual = (
                    (await _memory(config))[1] if get_settings().caller_memory_enabled else None
                )
                if card_usual is None or usual_first_unconfirmed(
                    held_call, state["messages"], card_usual
                ):
                    logger.info(
                        "model_decides: hold refused tool=%s usual_first", held_call["name"]
                    )
                    unpicked = ["service"]
        elif get_settings().require_caller_pick:
            unpicked = unpicked_fields(held_call, state["messages"])
            if "service" in unpicked and not routine:
                # The caller's usual (D13, G-D32): from the memory card when it is on, else from
                # a history read this conversation. "The usual" said alone, with no venue, is
                # never the pick: it is confirmed first. A yes to the concierge putting it to
                # them picks its service. Never a time; the readback and the explicit yes still
                # decide (ADR-0008).
                card_usual = (
                    (await _memory(config))[1] if get_settings().caller_memory_enabled else None
                )
                if card_usual is not None:
                    unpicked = unpicked_fields(held_call, state["messages"], card_usual)
                usuals = [u for u in (card_usual, history_usual(state["messages"])) if u]
                if "service" in unpicked and any(
                    usual_offer_accepted(held_call, state["messages"], usual, is_plain_yes)
                    for usual in usuals
                ):
                    logger.info("caller pick: service picked by a yes to the usual offered")
                    unpicked = [field for field in unpicked if field != "service"]
        if unpicked and repeats_refused_proposal(held_call, state["messages"]):
            # Never refuse the same proposal twice in a row: the caller is stuck behind a pick
            # the guard cannot read. The readback and the explicit yes still decide.
            logger.info(
                "caller pick: repeat of a refused proposal let through tool=%s unpicked=%s",
                held_call["name"],
                unpicked,
            )
            unpicked = []
        if unpicked:
            logger.info(
                "caller pick: hold refused tool=%s unpicked=%s", held_call["name"], unpicked
            )
            results.append(
                ToolMessage(
                    content=refusal_for_hold(held_call, state["messages"], unpicked) or "",
                    tool_call_id=held_call["id"] or "",
                )
            )
            if refused_this_turn(state["messages"]):
                # The model was refused once this turn and proposed again: it is not going
                # to ask. The brain asks, in its own words, and the turn ends with no
                # further model call (#273).
                logger.info("caller pick: refused twice in one turn, ending it")
                results.append(
                    AIMessage(
                        content=refusal_question(unpicked),
                        additional_kwargs={FIXED_REPLY_MARK: True},
                    )
                )
            return {"messages": results}

        tool = tools_by_name[held_call["name"]]
        held_result = await tool.ainvoke(held_call, config)
        assert isinstance(held_result, ToolMessage)

        # The typed hold rides on ``artifact``; ``content`` is the text the model reads. A refusal
        # (expired slot, kill switch, ownership check) has no artifact.
        hold = held_result.artifact if isinstance(held_result.artifact, dict) else None
        if not hold or "hold_id" not in hold:
            # Hand the backend's recovery instruction back to the model — nothing to confirm. This
            # IS the answer to held_call['id'] (a refusal, not a hold), so it's the only message.
            # A refusal over one of the caller's bookings carries that clash for its card, which
            # goes out once per call (owner decision 2026-12-12); the model says the refusal.
            refused = clashes.told("", (hold or {}).get("clashes") or [], state["messages"])
            if hold is not None and "clashes" in hold:
                held_result.artifact = {"clashes": refused.cards}
            clashes.stamp([held_result], held_result.tool_call_id, refused.record)
            results.append(held_result)
            return {"messages": results}

        # Backstop (FR-008/INV-001/INV-003): a hold that cannot be pinned to a determinate clock
        # must never reach the caller as something to confirm. ``Hold`` already enforces this at
        # construction (``IanaTimezone``/``AwareDatetime`` in ``tools/contracts.py``), so today's
        # stub can never trip this — it exists for a weaker future backend or a malformed artifact
        # from any other source. Release rather than leave dangling, and answer `held_call['id']`
        # with a recovery instruction — exactly like the refusal branch above, just one hold later.
        if not _hold_is_anchored(hold):
            principal = _principal(config)
            await _release_quietly(principal, backend, hold["hold_id"])
            logger.warning(
                "gate backstop: released an unanchored hold hold_id=%s action=%s thread=%s",
                hold.get("hold_id"),
                hold.get("action"),
                (config or {}).get("configurable", {}).get("thread_id"),
            )
            results.append(
                ToolMessage(
                    content=(
                        "This hold was released: the time could not be bound to the location's "
                        "clock. Re-check current_date with the location and hold again."
                    ),
                    tool_call_id=held_call["id"] or "",
                )
            )
            return {"messages": results}

        # A calendar clash the caller has not heard yet is warned of before any readback asks to
        # book over it (golden round 5, FX-06; owner decision on CL-01, CL-07): the proposal is
        # released and the model is told the clash with its time and the nearest other free
        # times, to say in one reply. The clashing time is held only once the caller, having
        # heard it, still picks it: then this check passes and the readback leaves the clash
        # sentence out (said once). Always-confirm is untouched: nothing is held here at all.
        # ``clash_ok`` (owner decision 2026-12-12): honoured ONLY when the caller has actually
        # heard every calendar clash in this hold before their latest turn (via an earlier FX-06
        # not-held answer or an agent reply after ``check_schedule_conflicts``). If any calendar
        # clash is still unwarned, treat ``clash_ok`` as unset: release and return the FX-06
        # not-held answer. Still warn-only: the time is never refused, and only a yes books.
        clash_ok = (held_call.get("args") or {}).get("clash_ok") is True
        unwarned = (
            clashes.unwarned_events(hold.get("clashes") or [], state["messages"])
            if hold.get("action") in (HoldAction.CREATE.value, HoldAction.RESCHEDULE.value)
            else []
        )
        if unwarned:
            from concierge.tools import capabilities

            await _release_quietly(_principal(config), backend, hold["hold_id"])
            typed = Hold.model_validate(hold)
            warned = [n for n in typed.clashes if n.key in {str(u["key"]) for u in unwarned}]
            shown = clashes.told("", [n.model_dump(mode="json") for n in warned], state["messages"])
            answer = ToolMessage(
                content=capabilities.clash_not_held(typed, warned),
                tool_call_id=held_call["id"] or "",
                name=held_call["name"],
                artifact={"clashes": shown.cards},
            )
            clashes.stamp([answer], answer.tool_call_id, shown.record)
            answer.response_metadata = {
                **answer.response_metadata,
                clashes.FREE_INSTEAD_KEY: [t.isoformat() for t in typed.free_instead],
            }
            logger.info(
                "clash: hold released, not yet heard tool=%s free_instead=%d",
                held_call["name"],
                len(typed.free_instead),
            )
            results.append(answer)
            return {"messages": results}

        # A write that WILL be held is deliberately not answered here — ``confirm`` is the sole
        # answerer of ``held_call['id']`` once the user's decision is known (yes/no/unclear all
        # fold into one ToolMessage there). Answering it here too would leave two ToolMessages
        # against the same toolUse block, which real Bedrock rejects on the next model call.

        # A clash is shown as a card and spoken once per call (owner decision 2026-12-12, golden
        # CL-05): a clash this call already said is left out of the readback, and a card already
        # shown is not sent again. Decided here, once per hold: ``gate`` is never replayed.
        said = clashes.told(
            hold["summary"],
            hold.get("clashes") or [],
            state["messages"],
            heard_events=clash_ok,
        )
        summary = _prepend_same_turn_calendar_writes(said.summary, state["messages"], results)
        pending: PendingConfirmation = {
            "hold_id": hold["hold_id"],
            "action": hold["action"],
            "summary": summary,
            "expires_at": hold["expires_at"],
            "tool_call_id": held_call["id"] or "",
            "business_name": hold.get("business_name"),
            "service": hold.get("service"),
            "prepayment": hold.get("prepayment"),
            "start_at": hold.get("start_at"),
            "time_zone": hold.get("timezone"),
        }
        if said.cards:
            pending["clash_cards"] = said.cards
        if said.record:
            pending["clash_record"] = said.record
        return {"messages": results, "pending_confirmation": pending}

    async def _run_calendar_writes(
        calls: list[Any], config: RunnableConfig, *, already: int
    ) -> list[ToolMessage]:
        """Run calendar item writes one at a time, in the order the model asked for them, and
        answer each ``tool_call_id`` exactly once (ADR-0008 addendum 2026-11-06).

        Sequential, never gathered like the reads (FR-043): two writes in one batch may touch the
        same item, and the caller hears them reported in the order they asked. Each write's
        outcome — saved, refused by the calendar, failed — is its own answer, so the reply can
        report every one (FR-024). A write with no verified caller fails closed (INV-001): the
        tool raises before any request exists, and the refusal still answers its call — leaving
        it open would break the thread on the next model call.

        At most ``CALENDAR_WRITES_PER_TURN`` per caller turn. A model step asking for more than
        that at once sends none and asks the caller to split the request (FR-023); a write
        beyond the fifth across the turn's passes (``already`` counts the earlier ones) is
        refused and not sent (FR-042). Both refusals still answer their calls.
        """
        if len(calls) > CALENDAR_WRITES_PER_TURN:
            for call in calls:
                _log_calendar_write(call["name"], "refused", "batch_too_large")
            return [_cap_refusal(call, _SPLIT_THE_REQUEST) for call in calls]
        answered: list[ToolMessage] = []
        for index, call in enumerate(calls):
            if already + index >= CALENDAR_WRITES_PER_TURN:
                _log_calendar_write(call["name"], "refused", "turn_cap")
                answered.append(_cap_refusal(call, _BEYOND_THE_FIFTH))
                continue
            try:
                result = await tools_by_name[call["name"]].ainvoke(call, config)
            except PermissionError:
                logger.warning("calendar write refused: no verified caller tool=%s", call["name"])
                result = ToolMessage(
                    content=(
                        "Not saved: the caller could not be verified, so nothing was written. "
                        "Tell them their calendar was not changed and to try again after "
                        "signing in."
                    ),
                    tool_call_id=call["id"] or "",
                )
            assert isinstance(result, ToolMessage)
            answered.append(result)
        return answered

    def _calendar_writes_this_turn(messages: Sequence[Any]) -> int:
        """Calendar writes already asked for in this caller turn, before the model's latest step.

        A caller turn runs from their latest message; every agent pass since then counts. A call
        the cap refused was never sent and does not count. A call with no answer yet does — it
        may have been sent (FR-045), and counting it errs towards refusing, not over-writing.
        """
        start = 0
        for index in range(len(messages) - 1, -1, -1):
            if isinstance(messages[index], HumanMessage):
                start = index + 1
                break
        earlier = messages[start:-1]
        capped = {
            m.tool_call_id
            for m in earlier
            if isinstance(m, ToolMessage)
            and isinstance(m.artifact, dict)
            and m.artifact.get(_CAP_REFUSAL_KEY)
        }
        return sum(
            1
            for m in earlier
            if isinstance(m, AIMessage)
            for call in m.tool_calls
            if call["name"] in CALENDAR_WRITE_TOOLS and call["id"] not in capped
        )

    def route_gate(state: ConciergeState) -> str:
        """After the gate: pause for confirmation if a write was held, else return to the model.

        ``gate`` always answers every ``tool_call_id`` itself (reads run there directly), so there
        is nothing left for a separate tools node to do.
        """
        if not state.get("pending_confirmation"):
            last = state["messages"][-1] if state.get("messages") else None
            if isinstance(last, AIMessage) and last.additional_kwargs.get(FIXED_REPLY_MARK):
                return END
            return "agent"
        return "confirm"

    def route_confirm(state: ConciergeState) -> str:
        """After ``confirm``: the fixed reply a payment report ends the turn with is the last word
        (no model call that could propose another hold, FR-013); otherwise as after ``gate``."""
        if not state.get("pending_confirmation"):
            last = state["messages"][-1] if state.get("messages") else None
            if isinstance(last, AIMessage) and last.additional_kwargs.get(PAYMENT_OUTCOME_MARK):
                return END
        return route_gate(state)

    _FALLBACK_REPLY = "Please answer yes or no to continue."
    # With spoken replies on, how long a side reply may be (golden CF-04, PT-05: 31-46 words). The
    # yes-or-no question is the one question in it.
    _SIDE_REPLY_LENGTH = (
        " Say it all in 25 words or fewer, with the yes-or-no question as the only question: no "
        'second question and no offer before it ("or shall I look at other times?").'
    )
    # What an unclear answer adds to the gate's interrupt; a re-statement asks the action again
    # without them.
    _RE_ASK_KEYS = ("clarification_needed", "assistant_reply")
    # What marks a gate's payload as carrying the approval request, or as one it has already sent.
    _APPROVAL_KEYS = (APPROVAL_REQUEST_KEY, APPROVAL_OPEN_KEY)
    # Unclear answers tolerated before the hold is released rather than asked about again.
    _MAX_UNCLEAR_ATTEMPTS = 3

    # Side replies already generated, keyed by (hold_id, attempt). LangGraph replays the whole
    # ``confirm`` node body on every resume, re-consuming each earlier unclear answer — which
    # re-invoked the side model and made the caller hear a question they had already answered
    # (2026-08-26, two ``node=side_reply`` calls with byte-identical input). The replay itself is
    # load-bearing for the attempt tally and must stay; only the model CALL is made idempotent.
    #
    # This cache, not graph state: ``interrupt()`` raises to suspend, so a waiting node never
    # returns and never writes state — mutating ``pending`` mid-node is silently discarded
    # (verified). It lives on the graph closure, so it is per-process and bounded by the hold's
    # own lifetime; entries are dropped as soon as the gate resolves. A cold process (or a resume
    # served by another task) simply misses and regenerates, which is the pre-existing behaviour
    # rather than a new failure mode — the reply is a courtesy restatement, never an authority.
    _side_replies: dict[tuple[str, int], str] = {}

    def _forget_side_replies(hold_id: str) -> None:
        """Drop every cached reply for a hold once its gate has resolved."""
        for key in [k for k in _side_replies if k[0] == hold_id]:
            del _side_replies[key]

    async def _side_reply(
        state: ConciergeState, pending: PendingConfirmation, said: Any, config: RunnableConfig
    ) -> str:
        """Answer the user's side question during a pending confirmation, without touching state.

        Builds a temporary history — the durable ``state["messages"]`` plus one synthetic
        ``ToolMessage`` answering the held ``tool_call_id`` — and asks the turn's model to briefly
        answer from the tool results already in the conversation, then re-ask for yes/no. It holds
        no tools, so "from what you know" licensed a guess: on 2026-11-27 (call d3a55502) it
        answered "what are the next available days?" with a closed day and two open ones that no
        tool had returned. This history is Converse-valid by construction (the synthetic ToolMessage
        answers the one outstanding toolUse), but it is built fresh each call and never returned to
        the caller, so nothing here is persisted to the graph checkpoint.
        """
        synthetic = ToolMessage(
            content=(
                f"This action is still on hold awaiting the user's yes or no — NOTHING has been "
                f"booked, committed, or confirmed. Hold summary: {pending['summary']}. The user "
                f"just said: {said!r}. If that is a QUESTION, answer it briefly, but ONLY from "
                "what a tool result earlier in this conversation says: you cannot look anything "
                "up now. Never say a venue is open or closed on a day or name its hours, and "
                'never describe a day no tool result covers: a day with nothing free is "nothing '
                'free", never "closed". If the answer needs something no tool result here shows '
                "(another day's times, opening hours), do not guess: say you can check that if "
                "they would rather not take this one. Then ask them to confirm yes or no. If it "
                "is NOT a question — it was "
                "garbled, or it was an answer you could not read as yes or no — say only a short "
                'check like "Sorry, was that a yes?" and NOTHING else. Do not restate the '
                "summary, the price, the time or the place: they have already heard it, and "
                "hearing the whole proposal again reads as the call being stuck rather than as a "
                "question being repeated. Do not take any further action. You MUST NOT say or "
                "imply that anything is booked, confirmed, set, or done — it is not, and saying "
                "so would be false."
                + (_SIDE_REPLY_LENGTH if get_settings().spoken_replies_enabled else "")
            ),
            tool_call_id=pending["tool_call_id"],
        )
        temporary_messages = [
            *answer_unanswered_tool_calls(
                state["messages"],
                protected_tool_call_ids=(pending["tool_call_id"],),
                outcome_unknown_tools=CALENDAR_WRITE_TOOLS,
            ),
            synthetic,
        ]

        try:
            # Part of the turn it interrupts, so served on the tier that turn has reached (TC-029).
            model, tier = _model_for(_turn_tier(state["messages"], _modality(config)))
            # Never streamed (``nostream``): the reply reaches the client once, as the interrupt's
            # ``assistant_reply``, which every client speaks. Streamed too, it went out a second
            # time as ``token`` text and the caller heard it twice (2026-11-27), and a reply
            # replaced below for claiming completion had already been sent.
            with model_tier(tier):
                response = await model.ainvoke(
                    [_system_for(state, _modality(config)), *temporary_messages],
                    merge_configs(config, {"tags": [TAG_NOSTREAM]}),
                )
            _log_token_usage(response, "side_reply", config, tier)
        except Exception:
            logger.warning(
                "side reply model call failed hold_id=%s — falling back to static prompt",
                pending["hold_id"],
                exc_info=True,
            )
            return _FALLBACK_REPLY

        # response.text handles both a plain string and a content-block list (and the model may
        # reply with tool_calls and no text at all, hence the fallback below).
        text = str(response.text).strip()
        if not text:
            return _FALLBACK_REPLY
        # STRUCTURAL backstop, not merely a prompt rule. This reply is spoken while the hold is
        # still pending, so a model that claims completion tells the caller their booking exists
        # when it does not — which is exactly what happened on 2026-08-21 ("That's confirmed — your
        # haircut is booked", against zero commits). A prompt cannot guarantee this; dropping the
        # reply can. Nothing of value is lost: the caller still gets asked to confirm.
        if _claims_completion(text):
            logger.warning(
                "side reply claimed completion while hold_id=%s was still pending — replacing it",
                pending["hold_id"],
            )
            return _FALLBACK_REPLY
        if get_settings().spoken_replies_enabled:
            # Spoken, and within the length net (golden CF-04, PT-05: 31-46 words): it keeps the
            # first sentence and the closing yes-or-no question. The readback is not in it.
            return _spoken(response.content, state["messages"])
        return text

    def _unclear_cap_reached(pending: PendingConfirmation) -> dict:
        """The update that ends a gate after too many unclear answers (the hold is already
        released by the caller of this)."""
        _forget_side_replies(pending["hold_id"])
        return {
            "messages": [
                ToolMessage(
                    content=(
                        "No clear yes or no was given after repeated attempts, so the "
                        "hold was released. Nothing was booked or changed. Acknowledge "
                        "and offer to start over or help another way."
                    ),
                    tool_call_id=pending["tool_call_id"],
                )
            ],
            "pending_confirmation": None,
        }

    async def _lapsed_before_approval(principal: Principal, pending: PendingConfirmation) -> dict:
        """Release a prepaid hold whose time ran out before a yes could send its approval request
        (#274), and end the turn on the fixed line that says so."""
        await _release_quietly(principal, backend, pending["hold_id"])
        _forget_side_replies(pending["hold_id"])
        logger.info("approval not sent: the hold ran out hold_id=%s", pending["hold_id"])
        return {
            "messages": [
                ToolMessage(
                    content="The hold ran out before it was approved, so nothing "
                    "was booked and the caller has been told.",
                    tool_call_id=pending["tool_call_id"],
                ),
                AIMessage(
                    content=hold_lapsed_sentence(),
                    additional_kwargs={PAYMENT_OUTCOME_MARK: True},
                ),
            ],
            "pending_confirmation": None,
        }

    # What a yes that failed a hard check is answered with (#286): the model read a yes, so its
    # own words would only repeat it. Fixed, so it never restates the proposal or claims anything.
    _BLOCKED_YES_REPLY = "Just to be sure, shall I go ahead with that? Please say yes or no."
    # Model passes a question at an open hold may take: each may run reads (#286).
    _QUESTION_PASSES = 3

    async def _judge(
        state: ConciergeState,
        pending: PendingConfirmation,
        answer: Any,
        prompt: Mapping[str, Any],
        config: RunnableConfig,
    ) -> tuple[consent.Verdict, str | None]:
        """The model's verdict on one gate answer, and the hard check a yes failed (``None`` when
        it may commit), under ``model_decides`` (#286; ``brain/consent.py``).

        Served on the deep tier; the fast tier answers only when deep runs out of time, and its
        yes never commits. No verdict, a failed call and an answer with no words are all
        unclear. Logs the verdict and the check, never the words, the quote or the reason."""
        words = _answer_text(answer).strip()
        if not words:
            logger.info(
                "model_decides: verdict=unclear check=no_words hold_id=%s", pending["hold_id"]
            )
            return consent.Verdict.UNCLEAR, "no_words"
        hold_ref = consent.hold_reference(pending["hold_id"])
        heard = answer.get(consent.HEARD_KEY) if isinstance(answer, dict) else None
        messages = consent.judge_messages(
            hold_ref=hold_ref,
            action=str(pending["action"]),
            summary=pending["summary"],
            readback=str(prompt.get("assistant_reply") or pending["summary"]),
            words=words,
            heard=heard if isinstance(heard, Mapping) else None,
            history=state["messages"],
        )
        try:
            response, served, fallback = await _invoke_bounded(
                ModelTier.DEEP,
                [consent.VERDICT_TOOL],
                messages,
                merge_configs(config, {"tags": [TAG_NOSTREAM]}),
                "consent_verdict",
            )
        except Exception:
            logger.warning(
                "model_decides: verdict call failed hold_id=%s", pending["hold_id"], exc_info=True
            )
            return consent.Verdict.UNCLEAR, "verdict_failed"
        verdict = consent.verdict_of(response)
        if verdict is None:
            logger.info(
                "model_decides: verdict=unclear check=no_verdict hold_id=%s", pending["hold_id"]
            )
            return consent.Verdict.UNCLEAR, "no_verdict"
        blocker = consent.commit_blocker(
            verdict,
            hold_ref=hold_ref,
            words=words,
            own_words=not _delegated(answer),
            fallback=fallback,
        )
        logger.info(
            "model_decides: verdict=%s check=%s tier=%s hold_id=%s",
            verdict.verdict,
            blocker or "passed",
            served.value,
            pending["hold_id"],
        )
        return consent.Verdict(verdict.verdict), blocker

    async def _hold_question_reply(
        state: ConciergeState, pending: PendingConfirmation, answer: Any, config: RunnableConfig
    ) -> str:
        """Answer the caller's question at an open hold, with read tools, the hold kept open
        (#286; replaces ``_side_reply`` under ``model_decides``, and answers a question with
        the flag off too: golden round 5, FX-10, PT-05).

        Like ``_side_reply`` the history is temporary: the held ``tool_call_id`` is answered by a
        synthetic message for this call only, and nothing here reaches the checkpoint. Unlike it,
        the model may call the reads (``my_bookings``, ``get_availability``, …) up to
        ``_QUESTION_PASSES`` times, so a booking's state is read, never guessed. No hold, commit
        or calendar write is in its catalog, and a reply that claims completion is replaced."""
        said = _answer_text(answer)
        if _objects_to_terms(said) and not _asks_a_question(said):
            instruction = (
                "The caller is objecting to the price or terms of this hold — they have NOT "
                "agreed to it. Call search_providers or find_openings (and get_service_pricing "
                "or get_availability if needed) to look for a cheaper or better-fitting "
                "alternative, then offer what you found briefly in one spoken reply. Never invent "
                "prices, venues or times that a tool result has not shown, and never say a venue "
                'is open or closed on a day (a day with nothing free is "nothing free", never '
                '"closed"). Do not push them to accept the current hold. Do not propose or hold '
                "anything else now. You MUST NOT say or imply that this action is booked, "
                "confirmed, set or done."
            )
        else:
            instruction = (
                "If that is a question, answer it briefly. You may call the read tools you have "
                "(my_bookings, get_availability, get_service_pricing, search_providers, "
                "find_openings, …) to check: never state a booking's status, a free time or "
                "opening hours that a tool result has not shown. Never say a venue is open or "
                'closed on a day: a day with nothing free is "nothing free", never "closed". Then '
                "ask them to confirm yes or no. If it is not a question, say only a short check "
                'like "Sorry, was that a yes?". Do not propose or hold anything else now. You MUST '
                "NOT say or imply that this action is booked, confirmed, set or done."
            )
        synthetic = ToolMessage(
            content=(
                "This action is still on hold awaiting the caller's yes or no: NOTHING has been "
                f"booked, changed or confirmed. Hold summary: {pending['summary']}. The caller "
                f"just said: {said!r}. {instruction}"
            ),
            tool_call_id=pending["tool_call_id"],
        )
        history: list[Any] = [
            *answer_unanswered_tool_calls(
                state["messages"],
                protected_tool_call_ids=(pending["tool_call_id"],),
                outcome_unknown_tools=CALENDAR_WRITE_TOOLS,
            ),
            synthetic,
        ]
        reads = [
            t
            for t in bound_tools
            if t.name not in SIDE_EFFECTING_TOOLS and t.name not in CALENDAR_WRITE_TOOLS
        ]
        read_names = {t.name for t in reads}
        modality = _modality(config)
        decides = get_settings().model_decides
        tier = _decided_tier(state["messages"], modality, decides)
        quiet = merge_configs(config, {"tags": [TAG_NOSTREAM]})
        recorded = ((config or {}).get("configurable") or {}).get(HOLD_QUESTION_TOOLS_CONFIG_KEY)
        system = _system_for(state, modality)
        if decides:
            system = _with_turn_context(system, await _turn_context(config))
        for pass_num in range(1, _QUESTION_PASSES + 1):
            try:
                response, _served, _fallback = await _invoke_bounded(
                    tier, reads, [system, *history], quiet, "hold_question"
                )
            except Exception:
                logger.warning(
                    "hold question call failed hold_id=%s, falling back to the static prompt",
                    pending["hold_id"],
                    exc_info=True,
                )
                return _FALLBACK_REPLY
            if not _calls_tools(response):
                text = str(response.text).strip()
                if not text or _claims_completion(text):
                    return _FALLBACK_REPLY
                if get_settings().spoken_replies_enabled:
                    return _spoken(response.content, state["messages"])
                return text
            history.append(response)
            # A call whose arguments did not parse is answered too, or the next pass is refused.
            history.extend(_invalid_call_answers(response))
            for call in response.tool_calls:
                error = _input_error(call)
                if error is None and call["name"] not in read_names:
                    error = ToolMessage(
                        content=(
                            "Not run: while a proposal waits for the caller's yes or no, only "
                            "reads can run. Nothing was done."
                        ),
                        tool_call_id=call["id"] or "",
                        status="error",
                    )
                if error is not None:
                    tool_result: Any = error
                else:
                    tool_result = await tools_by_name[call["name"]].ainvoke(
                        call,
                        with_thread_messages(quiet, state["messages"])
                        if call["name"] in THREAD_READING_TOOLS
                        else quiet,
                    )
                history.append(tool_result)
                if isinstance(recorded, list):
                    recorded.append(
                        {
                            "name": call["name"],
                            "args": dict(call.get("args") or {}),
                            "tool_call_id": call.get("id") or "",
                            "result_content": str(
                                tool_result.content
                                if hasattr(tool_result, "content")
                                else tool_result
                            ),
                            "agent_pass": pass_num,
                        }
                    )
        return _FALLBACK_REPLY

    async def confirm(state: ConciergeState, config: RunnableConfig) -> dict:
        """Pause for the user, then commit or release. The only path to a write.

        ``interrupt`` suspends the graph here and persists the checkpoint; the value passed to
        ``Command(resume=...)`` on the next turn becomes ``answer``. Text taps, typed replies, and
        spoken replies all land here identically (INV-011).
        """
        pending = state["pending_confirmation"]
        assert pending is not None

        principal = _principal(config)
        prompt: dict[str, Any] = {
            "type": "confirm_booking",
            "hold_id": pending["hold_id"],
            "action": pending["action"],
            "summary": pending["summary"],
            "expires_at": pending["expires_at"],
        }
        if pending.get("clash_cards"):
            # The clash cards that go out with this readback (the API sends them; never on the
            # ``confirm`` event itself).
            prompt[clashes.CLASH_CARDS_KEY] = pending["clash_cards"]
        # A booking that is paid in the app is never sent to the hold confirm (concierge-prepaid-
        # checkout, INV-004): a yes to it, typed, spoken or tapped, is answered by sending the
        # APPROVAL REQUEST (voice-gateway-relay-only FR-033, FR-035): ``approval_prompt``, whose
        # ``approval_request`` facts the API draws as the approval card (the payment card with it)
        # and whose sentence says the request is out. The SAME interrupt stays live with the hold
        # open, and a further yes sends the request again, never a line about the screen (FR-041).
        # This pass is also where the node is re-entered after the hold confirm refused
        # ``prepayment_required`` (below), so the first interrupt of that pass already carries the
        # request: the caller has just said yes and is owed the reason it did not book. A booking
        # not known to be prepaid reads as it always did: until #275 a yes to a free hold commits.
        approval_prompt = {
            **prompt,
            APPROVAL_REQUEST_KEY: approval_facts(pending),
            "assistant_reply": approval_request_sentence(pending.get("prepayment")),
        }
        # True once an approval request was raised for this hold: the confirm card is not drawn for
        # it again (the approval card replaced it). Rebuilt by the replay, like ``attempts``.
        decides = get_settings().model_decides
        approval_open = bool(pending.get("prepayment_required")) or bool(
            decides and pending.get("approval_requested")
        )
        if approval_open:
            prompt = approval_prompt

        def _carrying_approval(base: dict[str, Any]) -> dict[str, Any]:
            """``base`` for a re-ask: never a new approval request, and no confirm card once one
            has been raised."""
            plain = {k: v for k, v in base.items() if k not in _APPROVAL_KEYS}
            return {**plain, APPROVAL_OPEN_KEY: True} if approval_open else plain

        # With the model deciding (#286) each run of this node judges ONE answer and, unless it
        # resolves the gate, returns with what it decided recorded on the hold and re-enters
        # (``route_confirm``). The reply that run wrote is what this run's interrupt speaks.
        judged_reply = pending.get("judged_reply") if decides else None
        if judged_reply:
            prompt = {
                **_carrying_approval(prompt),
                "clarification_needed": (
                    "The action is still pending: please answer yes or no to continue."
                ),
                "assistant_reply": judged_reply,
            }
        # A change of course the model read in the answer (#286): the caller's words become their
        # turn, as ``_new_request``'s do with the flag off.
        judged_change: str | None = None

        # ``attempts`` counts only answers that were not clear: a yes to a prepaid booking is clear,
        # so it is never counted toward the cap that releases the hold.

        # Loop the interrupt here on an unclear answer instead of returning to ``agent``: that keeps
        # exactly one interrupt live on the thread for as long as the hold is open, so the client
        # always has something to resume and ``pending_confirmation`` can never go stale (previously,
        # falling through to ``agent`` consumed the interrupt while the hold was still open — the
        # next "yes" had nothing to resume and either stranded the hold or double-proposed it).
        # The unclear text itself is folded into the recovery message the model sees, so a
        # clarifying question ("how much is it again?") actually reaches the model instead of being
        # silently discarded.
        # NOTE: on UNCLEAR, a SIDE model call (the turn's tier) answers the user's question before
        # re-interrupting — see ``_side_reply`` below. The synthetic messages built for that call are
        # never persisted to state; only the reply text rides the next interrupt payload as
        # ``assistant_reply``.
        #
        # LangGraph replays this node body on every resume, re-consuming every earlier answer. That
        # replay is LOAD-BEARING for ``attempts`` (see below) and must not be removed — but the side
        # call is NOT a pure recomputation: its output is spoken. Re-running it made the caller hear
        # a question they had already answered, verbatim, on the resume that carried their "yes"
        # (2026-08-26; two ``node=side_reply`` calls with byte-identical input). So replies already
        # delivered are replayed from ``_side_replies`` and only a genuinely NEW unclear answer
        # reaches the model.
        # A payment report (concierge-prepaid-checkout FR-009..FR-013) is the app's word that the
        # card payment ended. It ends the gate of a booking known to be paid in the app, and only
        # that one: a report that names another hold, or any hold not known to be prepaid, is no
        # answer at all, so the same interrupt stays live and nothing is asked of the model.
        # Pure in ``answer``, so the replay agrees.
        def _report_for_this_hold(value: Any) -> Any:
            report = payment_report_of(value)
            if (
                report is not None
                and report.hold_id == pending["hold_id"]
                and known_prepaid(pending)
            ):
                return report
            return None

        # An approval report ends nothing but an approval: only ``not_approved`` for this hold is
        # read, and it never commits. ``approved`` is the app's word that it is now booking and
        # paying (the payment report then decides) or, for a free hold, #275's: no yes, no commit.
        def _approval_report_for_this_hold(value: Any) -> Any:
            report = approval_report_of(value)
            if (
                report is not None
                and report.hold_id == pending["hold_id"]
                and report.outcome == "not_approved"
            ):
                return report
            return None

        def _stray_report(value: Any) -> bool:
            return (is_payment_report_shaped(value) and _report_for_this_hold(value) is None) or (
                is_approval_report_shaped(value) and _approval_report_for_this_hold(value) is None
            )

        # The report that leaves the hold open and approvable (EC-005, FR-040): a not-approved
        # report, or a payment that did not go through for a reason the caller can try again
        # after. The turn says nothing was booked and the same interrupt stays live; the hold is
        # neither released nor committed. Pure in ``answer``, so the replay agrees.
        def _open_report(value: Any) -> Any:
            report = _approval_report_for_this_hold(value) or _report_for_this_hold(value)
            return report if report is not None and keeps_hold_open(report) else None

        answer = interrupt(prompt)
        # A local counter is correct here, despite the replay: LangGraph replays the WHOLE loop on
        # each resume, re-consuming every earlier answer, so `attempts` is rebuilt to its true
        # running total rather than reset. Verified by driving four separate resumes through the
        # graph — see test_unclear_cap_releases_the_hold_after_repeated_attempts. `restates` is
        # rebuilt the same way, which is what makes it durable: it is a count of resume values the
        # checkpoint already holds.
        attempts = 0
        restates = 0
        while True:
            if _gate_restated(answer):
                # The API re-stated this question over a barge-in and read none of the caller's
                # words (``GATE_RESTATED``). Ask the same question again — the action, not a re-ask
                # — and say how many times that has happened, for the API's once-per-hold rule.
                # Not an unclear answer: there were no words to be unclear. A new reply, so the
                # mark that the last one was cut is gone with it.
                restates += 1
                prompt = {
                    **_carrying_approval(
                        {
                            key: value
                            for key, value in prompt.items()
                            if key not in _RE_ASK_KEYS and key != UNHEARD_KEY
                        }
                    ),
                    RESTATES_KEY: restates,
                }
                answer = interrupt(prompt)
                continue
            if _gate_short_asked(answer):
                # A bare yes came over a readback that was not fully heard, and the one
                # restatement is spent (``GATE_SHORT_ASKED``): ask one short yes/no question
                # naming what is held, in the readback's place. Only an explicit yes, or a bare
                # yes to this question once it was fully heard, commits (#270).
                prompt = {
                    **_carrying_approval(
                        {
                            key: value
                            for key, value in prompt.items()
                            if key not in _RE_ASK_KEYS and key != UNHEARD_KEY
                        }
                    ),
                    "assistant_reply": short_question(pending),
                }
                answer = interrupt(prompt)
                continue
            if _gate_unheard_carried(answer):
                # A turn with no words met a readback cut before it was heard
                # (``GATE_UNHEARD_CARRIED``): keep the same interrupt live, now marked, so the
                # fact is in the checkpoint with the gate and not in any process.
                prompt = {**prompt, UNHEARD_KEY: True}
                answer = interrupt(prompt)
                continue
            if decides and _words_to_judge(answer):
                # The model reads the answer; code checks a yes (#286). Every branch below either
                # leaves the loop or returns, so this run judges exactly this one answer and a
                # resume never re-judges it.
                verdict, blocker = await _judge(state, pending, answer, prompt, config)
                if verdict is consent.Verdict.YES and blocker is None:
                    if known_prepaid(pending):
                        if _hold_lapsed(pending, backend, _received_at(answer)):
                            return await _lapsed_before_approval(principal, pending)
                        return {
                            "pending_confirmation": {
                                **pending,
                                "approval_requested": True,
                                "judged_reply": None,
                            }
                        }
                    decision = Confirmation.YES
                    break
                if verdict is consent.Verdict.NO:
                    decision = Confirmation.NO
                    break
                if verdict is consent.Verdict.CHANGE:
                    judged_change = _answer_text(answer) or None
                    decision = Confirmation.UNCLEAR
                    if judged_change is not None:
                        break
                if verdict is consent.Verdict.QUESTION:
                    reply = await _hold_question_reply(state, pending, answer, config)
                    return {"pending_confirmation": {**pending, "judged_reply": reply}}
                unclear = int(pending.get("judged_unclear") or 0) + 1
                if unclear > _MAX_UNCLEAR_ATTEMPTS:
                    await _release_quietly(principal, backend, pending["hold_id"])
                    return _unclear_cap_reached(pending)
                reply = (
                    _BLOCKED_YES_REPLY
                    if verdict is consent.Verdict.YES
                    else await _hold_question_reply(state, pending, answer, config)
                )
                return {
                    "pending_confirmation": {
                        **pending,
                        "judged_unclear": unclear,
                        "judged_reply": reply,
                    }
                }
            decision = _decide(answer, pending["action"])
            kept = _open_report(answer)
            if kept is not None:
                approval_open = True
                logger.info(
                    "approval not completed outcome=%s reason=%s: the hold stays open",
                    kept.outcome,
                    kept.reason,
                )
                said_so = (
                    not_approved_sentence(kept.reason)
                    if isinstance(kept, ApprovalReport)
                    else not_paid_retry_sentence(kept.reason)
                )
                answer = interrupt(
                    {
                        **_carrying_approval({k: v for k, v in prompt.items() if k != UNHEARD_KEY}),
                        "assistant_reply": said_so,
                    }
                )
                continue
            # A payment report for this hold, or an answer that asks for something else, leaves
            # the loop whatever it classified as: each is handled below, before a yes could commit.
            # Pure in ``answer``, so the replay agrees.
            if _report_for_this_hold(answer) is not None or (
                not decides
                and _new_request(answer, pending["summary"], pending["action"]) is not None
            ):
                break
            if _stray_report(answer):
                # Not counted toward the unclear cap and never answered by the model.
                answer = interrupt(_carrying_approval(prompt))
                continue
            if decision is Confirmation.YES and known_prepaid(pending):
                # A yes to a booking known to be paid in the app stays in the loop: it is answered
                # with the approval request, sent again on every further yes (FR-041), and never
                # reaches the hold confirm below. A "no" still leaves the loop and releases.
                # Judged by when this yes ARRIVED (the API's stamp on it), so a replay after the
                # expiry reads every earlier yes as it was read then (see ``stamp_receipt``).
                lapsed = _hold_lapsed(pending, backend, _received_at(answer))
                if lapsed:
                    # The hold's time ran out while the caller thought about it (#274): asking
                    # for an approval of a dead hold would only fail at the payment. Say so and
                    # offer to hold it again, the turn ending on a fixed line like a lapsed
                    # payment does (no model call that could propose another hold).
                    return await _lapsed_before_approval(principal, pending)
                approval_open = True
                answer = interrupt(approval_prompt)
                continue
            if decision is not Confirmation.UNCLEAR:
                break
            attempts += 1
            said = answer.get("text") if isinstance(answer, dict) else answer

            if attempts > _MAX_UNCLEAR_ATTEMPTS:
                # No clear yes/no after repeated tries — stop looping (bounds replay cost and a
                # voice-transcription garbage loop) and release the hold rather than leave it to
                # expire on its own.
                await _release_quietly(principal, backend, pending["hold_id"])
                return _unclear_cap_reached(pending)

            # ``attempts`` is 1-based and counts unclear answers in arrival order, so
            # (hold_id, attempts) identifies this specific answer across every replay of the node.
            # A hit means the caller has already HEARD this reply; regenerating it would re-ask a
            # question they have since answered. A miss is the genuinely new answer this resume
            # brought, and is the only path that reaches the model.
            reply_key = (pending["hold_id"], attempts)
            cached = _side_replies.get(reply_key)
            if cached is not None:
                reply = cached
            elif _asks_a_question(said) or _objects_to_terms(said):
                # A question or price/term objection may read first (golden FX-10: PT-05 "What are
                # the next available days?", CF-04 "Yes, but not at that price."): reads only, the
                # hold kept open. Cached like a side reply, so a replay neither reads nor speaks
                # again.
                reply = await _hold_question_reply(state, pending, said, config)
                _side_replies[reply_key] = reply
            else:
                reply = await _side_reply(state, pending, said, config)
                _side_replies[reply_key] = reply
            prompt = {
                **_carrying_approval({k: v for k, v in prompt.items() if k != UNHEARD_KEY}),
                "clarification_needed": (
                    f"That wasn't a clear yes or no (you said: {said!r}). The action is still "
                    "pending — please answer yes or no to continue, or ask your question through "
                    "the usual chat and then answer yes or no here."
                ),
                "assistant_reply": reply,
            }
            answer = interrupt(prompt)

        # The gate is resolving (yes or no), so this hold will never be replayed again — drop its
        # cached replies rather than let them accumulate for the life of the process. The cap path
        # above returns from inside the loop and clears its own entries there.
        _forget_side_replies(pending["hold_id"])

        # The card payment ended (FR-009..FR-013). The report is the app's word and the answer is
        # the backend's: a paid report is checked with ONE read of the caller's own appointment,
        # and "booked" is said only when that read returned Confirmed (INV-006). Whatever the
        # report said, the hold is released exactly once (FR-012) and the turn ENDS on a fixed
        # sentence: no model call that could propose another hold (FR-013). Read and release sit
        # here, after the interrupt loop, so a replay of the node on resume never repeats them.
        report = _report_for_this_hold(answer)
        if report is not None:
            status = None
            if report.outcome == "paid" and report.appointment_id:
                status = await capabilities.appointment_status(
                    principal, backend, report.appointment_id
                )
            await _release_quietly(principal, backend, pending["hold_id"])
            sentence = (
                paid_sentence(status)
                if report.outcome == "paid"
                else not_paid_sentence(report.reason)
            )
            logger.info("payment report outcome=%s reason=%s", report.outcome, report.reason)
            return {
                "messages": [
                    ToolMessage(
                        content="The card payment ended and the caller has been told the outcome.",
                        tool_call_id=pending["tool_call_id"],
                    ),
                    AIMessage(content=sentence, additional_kwargs={PAYMENT_OUTCOME_MARK: True}),
                ],
                "pending_confirmation": None,
            }

        # A change of course (P7, 2026-10-09): "Actually make it Tuesday instead" said to a
        # Saturday proposal. It used to be UNCLEAR, so the caller heard "Sorry, was that a yes?",
        # the hold stayed until a fourth unclear answer, and their words never reached the model:
        # after a "no" or the cap, they had to say Tuesday again. Now the hold is released and the
        # words join the history as the caller's turn, after the held call's one answer, so
        # ``agent`` acts on them at once. Before the commit below, so a "yes" that names another
        # day books nothing.
        request = (
            judged_change
            if decides
            else _new_request(answer, pending["summary"], pending["action"])
        )
        if request is not None:
            await _release_quietly(principal, backend, pending["hold_id"])
            logger.info(
                "gate: the caller asked for something else; released hold_id=%s thread=%s",
                pending["hold_id"],
                (config or {}).get("configurable", {}).get("thread_id"),
            )
            return {
                "messages": [
                    ToolMessage(
                        content=(
                            "The caller did not say yes: they asked for something else instead, "
                            f"so the hold was released. {_outcome_line(pending['action'])} Their "
                            "words follow as their own turn: act on them now, without asking them "
                            "to repeat what they asked for."
                        ),
                        tool_call_id=pending["tool_call_id"],
                    ),
                    HumanMessage(content=request),
                ],
                "pending_confirmation": None,
            }

        if decision is Confirmation.NO:
            await _release_quietly(principal, backend, pending["hold_id"])
            if _session_ended(answer):
                content = (
                    "The session ended before the caller answered, so the hold was released. "
                    f"{_outcome_line(pending['action'])}"
                )
            elif _gate_unheard(answer):
                content = (
                    "The caller moved on before this proposal reached them, so they never heard "
                    f"it and the hold was released. {_outcome_line(pending['action'])} Do not "
                    "bring it up unless they ask."
                )
            else:
                content = (
                    f"The user declined. {_outcome_line(pending['action'])} "
                    "Acknowledge plainly that nothing was changed; do not search or list "
                    "other times unless they asked for another option."
                )
            return {
                "messages": [ToolMessage(content=content, tool_call_id=pending["tool_call_id"])],
                "pending_confirmation": None,
            }

        tid = _thread_id(config)
        try:
            committed = await capabilities.confirm_hold(principal, backend, pending["hold_id"], tid)
        except (BackendError, capabilities.ToolDisabledError) as exc:
            logger.warning(
                "commit refused sub=%s hold_id=%s thread=%s: %s",
                principal.user_id,
                pending["hold_id"],
                tid,
                exc,
            )
            if isinstance(exc, PrepaymentRequired) and pending["action"] == HoldAction.CREATE:
                # The booking is paid in the app and nothing was committed: Go refuses BEFORE it
                # commits, so the hold is still active for the card to pay from (FR-006, EC-004).
                # Never release it and never confirm it again. Ask a NEW quote (the first could
                # not be read, or it said nothing was due), and re-enter this node with the answer
                # recorded: it is returned in the update, not mutated here, because a node that
                # suspends discards what it changed and the replay would then confirm a second
                # time. The held call stays unanswered; the re-entered pass answers it once, when
                # the caller says no or asks for something else.
                requote = await capabilities.requote_hold(principal, backend, pending["hold_id"])
                return {
                    "pending_confirmation": {
                        # A reply the model wrote for an earlier answer is not this pass's: the
                        # approval request is (#286; absent with the flag off).
                        **{k: v for k, v in pending.items() if k != "judged_reply"},
                        "prepayment": requote.model_dump(mode="json"),
                        "prepayment_required": True,
                    }
                }
            if isinstance(exc, CommitOutcomeUnknown):
                # The commit may have landed: releasing could free a booking that exists, and
                # "nothing was booked" could be false. Say neither (FR-022/FR-023).
                content = (
                    "The booking system did not confirm whether this went through, so the "
                    "outcome is unknown. Call my_bookings and read the caller's bookings before "
                    "saying anything about whether it happened."
                )
            else:
                await _release_quietly(principal, backend, pending["hold_id"])
                outcome = _outcome_line(pending["action"])
                if isinstance(exc, HoldExpired):
                    content = f"{outcome} The proposal lapsed; offer to propose it again."
                else:
                    # The hold existed: only the commit was refused. Without saying so the model
                    # told a caller "that one couldn't be held" (call e1f78839), which is false
                    # and hides the reason. Name the step, then the reason.
                    content = (
                        f"{outcome} The proposal itself went through, but the booking system "
                        f"refused it at the final step, after the caller's yes, so it was "
                        f"released. The reason: {exc}."
                    )
            return {
                "messages": [ToolMessage(content=content, tool_call_id=pending["tool_call_id"])],
                "pending_confirmation": None,
            }

        # Content is text for the model; the typed record rides on ``artifact`` so the API can
        # render a booking card without re-parsing prose.
        if (
            isinstance(committed, WaitlistEntry)
            and not committed.service
            and pending.get("service")
        ):
            # Go's waitlist entry names its services by id only. The name the caller confirmed is
            # the hold's own line, carried here with no extra request (the hold is what they said
            # yes to, so it is also what was written).
            committed = committed.model_copy(update={"service": pending["service"]})
        record = committed.model_dump(mode="json")
        # Audit trail independent of Langfuse (FR-072: "into both the trace backend and the backend
        # logs") — this line exists even when tracing is unconfigured. sub/act mirror the attenuated
        # delegation token shape (ADR-0008) so this reads the same way the real backend's audit will.
        # Logged from the REAL (unsubstituted) record — INV-005's audit trail is a compliance
        # control, not a privacy one (see test_pii_egress_invariants.py's INV-005 tests), and it
        # never leaves this process, so it is exempt from the vendor-boundary substitution below.
        logger.info(
            "commit sub=%s act=concierge action=%s hold_id=%s thread=%s result=%s",
            principal.user_id,
            pending["action"],
            pending["hold_id"],
            tid,
            record,
        )
        # INV-003/FR-017/FR-019: ``.content`` is model-visible text, so it carries NO identifier —
        # no booking_ref, business_id, location_id or handle. It used to carry the record run
        # through the handle layer, and the model read the handle out as "your booking reference
        # is h_b8f39a7322916f0d50d2c16c" (live eval 2026-10-07). The model is given what is worth
        # SAYING instead (service, business, day and time in the location's zone) and told the
        # reference is in the app. `.artifact` stays the REAL record — the app's booking card
        # shows the reference (handles.py's documented exemption for the gate's internal path).
        caller_zone = usable_zone((config or {}).get("configurable", {}).get(TIMEZONE_CONFIG_KEY))
        if caller_zone is None:
            _, profile_zone = await _caller_profile(principal)
            caller_zone = usable_zone(profile_zone)
        if caller_zone is None:
            getter = getattr(backend, "caller_timezone", None)
            if getter is not None:
                try:
                    caller_zone = usable_zone(await getter(principal))
                except Exception:  # noqa: BLE001 — never fail a commit that already happened
                    caller_zone = None
        return {
            "messages": [
                ToolMessage(
                    content=_committed_content(
                        pending["action"],
                        record,
                        business_name=pending.get("business_name"),
                        caller_timezone=caller_zone,
                        time_zone=pending.get("time_zone"),
                    ),
                    artifact=record,
                    name="confirm_hold",
                    tool_call_id=pending["tool_call_id"],
                )
            ],
            "pending_confirmation": None,
        }

    async def confirm_and_record(state: ConciergeState, config: RunnableConfig) -> dict:
        """``confirm``, with its answer to the hold's tool call carrying what the readback said
        and showed of its clashes (``brain/clashes.py``): the record a later hold is read against.
        An interrupt passes straight through; replays rebuild the answer and stamp it again."""
        out = await confirm(state, config)
        pending = state.get("pending_confirmation")
        if pending and pending.get("clash_record") and isinstance(out, dict):
            clashes.stamp(
                out.get("messages") or [], pending["tool_call_id"], pending["clash_record"]
            )
        return out

    builder: StateGraph = StateGraph(ConciergeState)
    builder.add_node("trim", trim)
    builder.add_node("agent", agent)
    builder.add_node("gate", gate)
    builder.add_node("confirm", confirm_and_record)

    # ``trim`` is the entry point and nothing else routes to it: the history is bounded once, at the
    # top of a turn. ``gate`` and ``confirm`` return straight to ``agent`` as before.
    builder.set_entry_point("trim")
    builder.add_edge("trim", "agent")
    builder.add_conditional_edges("agent", route, {"gate": "gate", END: END})
    builder.add_conditional_edges(
        "gate", route_gate, {"confirm": "confirm", "agent": "agent", END: END}
    )
    # ``confirm`` normally ends the gate and returns to ``agent``. It returns with the hold still
    # pending only when the hold confirm refused a prepaid booking: the same route as after
    # ``gate`` then re-enters it, so one interrupt stays live for the open hold.
    builder.add_conditional_edges(
        "confirm", route_confirm, {"confirm": "confirm", "agent": "agent", END: END}
    )

    compiled = builder.compile(checkpointer=checkpointer)
    # The model builder this graph was assembled with, for the one model call made outside it: the
    # ask to repeat (`brain/repeat_ask.py`). The same factory, so a test's scripted model and the
    # deployed tier routing both serve it.
    setattr(compiled, MODEL_FACTORY_ATTRIBUTE, model_factory)  # noqa: B010
    return compiled


MODEL_FACTORY_ATTRIBUTE = "concierge_model_factory"


def model_factory_of(graph: Any) -> ModelFactory | None:
    """The model factory a graph from :func:`build_graph` carries, or ``None`` for any other."""
    factory = getattr(graph, MODEL_FACTORY_ATTRIBUTE, None)
    return factory if callable(factory) else None
