"""The spoken reply must carry the ANSWER only — never the model working the answer out.

The prompt forbids thinking aloud, and the model does it anyway when a turn takes reasoning. On
2026-08-21 a caller heard six such lines, including "Let me reconsider — the user wanted today
around 3pm or 12" spoken mid-answer. That text arrives in the same message as the answer and with
no tool call attached, so the tool-call preamble filter cannot see it. This guard is the backstop.

Its bias is deliberate and asymmetric: dropping a real answer is worse than speaking an odd
sentence, because the caller loses information and cannot tell that they did. So the tests below
cover what must be CUT and, at equal length, what must SURVIVE.
"""

from __future__ import annotations

import logging

import pytest

from concierge.api import _is_deliberation, _is_empty_opener, _strip_deliberation

# Verbatim from the 02:53–02:54 call. These are the regression, not paraphrases of it.
TRANSCRIPT_DELIBERATION = [
    "The location isn't reported, so I need to ask where they'd like to search.",
    "Let me ask for the area.",
    "Let me reconsider — the user wanted today around 3pm or 12, or tomorrow around 12.",
    "Let me check availability at both for today (Friday) and tomorrow (Saturday), plus pricing.",
    "Let me find QuickClips Express first.",
    "I'll get that booked for you.",
]


@pytest.mark.parametrize("sentence", TRANSCRIPT_DELIBERATION[:-1])
def test_lines_the_caller_actually_heard_are_recognised_as_deliberation(sentence: str) -> None:
    assert _is_deliberation(sentence), f"would still be spoken aloud: {sentence!r}"


# --- what must survive: the asymmetry that makes this guard safe --------------------------------

ANSWERS = [
    "QuickClips Express can take you tomorrow at one, for thirty-five Australian dollars.",
    "Sharp and Co. are fully booked today, but they have Thursday at ten.",
    "You're booked. Men's haircut on Saturday at one in the afternoon. Reference SQ-0002.",
    "Which area would you like me to search?",
    "I can do Thursday at ten, or Friday at two. Which suits you?",
    "That's forty-five Australian dollars, and it takes half an hour.",
    "Tell me what suits and let me know — I'll hold it for you.",
    "I don't have your location. Which area should I look in?",
    "Nothing is available at that time, but I can put you on the waitlist.",
    "Your appointment is confirmed for Saturday the twenty-second.",
]


@pytest.mark.parametrize("sentence", ANSWERS)
def test_real_answers_are_never_mistaken_for_deliberation(sentence: str) -> None:
    """Over-trimming is the worse failure: the caller loses information and cannot tell."""
    assert not _is_deliberation(sentence), f"a real answer would be cut: {sentence!r}"


def test_let_me_know_mid_sentence_is_ordinary_speech() -> None:
    """ "let me" only signals narration as an OPENER; mid-sentence it is normal English.

    Guards the choice of prefix matching over substring matching — a substring test would silently
    eat this sentence.
    """
    assert not _is_deliberation("Tell me what suits and let me know.")
    assert _is_deliberation("Let me know the area first.") is True


# --- the mixed message: the exact shape that defeated the preamble filter ------------------------


def test_deliberation_is_cut_from_the_middle_of_a_real_answer() -> None:
    """The transcript's actual failure: one message, answer and thinking interleaved, no tool call.

    Everything the caller needs must survive; only the note-to-self goes.
    """
    text = (
        "Sharp & Co. in Fortitude Valley has no openings today or tomorrow. "
        "But QuickClips Express in West End has plenty on Saturday but nothing today. "
        "Let me reconsider — the user wanted today around 3pm or 12, or tomorrow around 12. "
        "Tomorrow it has slots at eleven or one."
    )
    result = _strip_deliberation(text)

    assert "Let me reconsider" not in result
    assert "the user wanted" not in result
    assert "Sharp & Co. in Fortitude Valley has no openings today or tomorrow." in result
    assert "Tomorrow it has slots at eleven or one." in result


def test_a_clean_answer_passes_through_untouched() -> None:
    """The common case must be a no-op — most turns contain no deliberation at all."""
    text = "QuickClips can take you tomorrow at one. Shall I hold it?"
    assert _strip_deliberation(text) == text


def test_text_that_is_entirely_deliberation_is_spoken_rather_than_swallowed() -> None:
    """Silence is the worst outcome: the caller waits on a turn that already finished.

    If every sentence looks like thinking, the guard gives up and speaks it. Something odd beats
    nothing at all, and the log line makes the case visible.
    """
    text = "Let me check that. I need to look at the options."
    assert _strip_deliberation(text) == text


def test_empty_and_whitespace_are_returned_unchanged() -> None:
    assert _strip_deliberation("") == ""
    assert _strip_deliberation("   ") == "   "


def test_third_person_reference_is_cut_wherever_it_appears() -> None:
    """ "the user" is near-proof a sentence was addressed to the model, not the caller.

    Unlike the openers, this is matched anywhere in the sentence — a concierge talking TO someone
    has no reason to call them "the user" at any position.
    """
    assert _is_deliberation("Based on that, the user probably wants the earlier slot.")
    assert _is_deliberation("The caller asked for midday.")
    assert not _is_deliberation("You probably want the earlier slot.")


def test_the_guard_is_scoped_to_the_spoken_register() -> None:
    """Wiring check: ``_stream_turn`` applies this to voice only, and at BOTH flush points.

    A reader can skim past a stray sentence; a listener cannot. Asserted against the source because
    the scripted model used elsewhere in these tests returns whole ``AIMessage`` objects, which the
    ``messages`` stream mode never yields as chunks — so an end-to-end variant would pass vacuously
    on an empty stream rather than proving anything. The live-service check is the real proof.
    """
    import inspect

    from concierge.api import _stream_turn

    source = inspect.getsource(_stream_turn)
    guarded = [line for line in source.splitlines() if "_strip_deliberation" in line]
    assert len(guarded) == 2, (
        "both the pass-boundary flush and the end-of-stream safety flush must be guarded; "
        f"found {len(guarded)}"
    )
    assert all('modality == "voice"' in line for line in guarded), (
        "the guard must be conditional on the spoken register, not applied to text replies"
    )


# --- content-free openers: not deliberation, but equally worth cutting ---------------------------


@pytest.mark.parametrize(
    "sentence",
    [
        "Here's what I found.",
        "Here are your options.",
        "I've had a look.",
        "Of course.",
        "Sure thing.",
        "Great question.",
    ],
)
def test_a_bare_opener_is_cut(sentence: str) -> None:
    """It announces the reply without being part of it, and the caller waits through every word."""
    assert _is_empty_opener(sentence), f"would still be spoken: {sentence!r}"


@pytest.mark.parametrize(
    "sentence",
    [
        "Here's what I found at QuickClips: nothing before one o'clock.",
        "Here are your options for Saturday, which are eleven or one in the afternoon.",
        "Of course I can move that booking to Thursday for you.",
    ],
)
def test_an_opener_that_carries_content_survives(sentence: str) -> None:
    """The length bound is the whole distinction — a running-on opener is the answer."""
    assert not _is_empty_opener(sentence), f"a real answer would be cut: {sentence!r}"


def test_the_opener_is_stripped_from_the_front_of_a_real_answer() -> None:
    """The 02:54 call's leftover: a correct answer preceded by a sentence that says nothing."""
    text = "Here's what I found. QuickClips can take you tomorrow at one for thirty-five dollars."
    result = _strip_deliberation(text)
    assert result == "QuickClips can take you tomorrow at one for thirty-five dollars."


# --- log hygiene: the diagnostic must carry the signal, never the model's words -------------------
#
# FR-012 forbids logging the model's generated text; FR-013 requires the diagnostic that motivated
# it to keep firing anyway, in a form that carries no conversational content. TC-013 and TC-014 are
# a pair on purpose: TC-013 alone would pass just as well if someone deleted the log line entirely,
# so TC-014 is the positive control proving the diagnostic path was actually exercised.

SENTINEL = "Let me reconsider the zzyzx-flamingo booking before answering."


def test_no_log_record_carries_the_models_generated_text(caplog: pytest.LogCaptureFixture) -> None:
    """TC-013 / FR-012. Checked against both the formatted message and the raw args.

    A fix that removes the text from the format string but leaves it sitting in ``record.args``
    would still egress it to any handler that logs structured fields (e.g. JSON logging), so both
    are asserted.
    """
    text = f"QuickClips can take you tomorrow at one. {SENTINEL} Shall I hold it?"
    with caplog.at_level(logging.WARNING, logger="concierge.api"):
        _strip_deliberation(text)

    for record in caplog.records:
        assert SENTINEL not in record.getMessage()
        assert SENTINEL not in repr(record.args)


def test_the_diagnostic_still_fires_with_the_stripped_sentence_signal(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """TC-014 / FR-013, positive control (load-bearing).

    Proves TC-013 passes because the text was removed from the log, not because the log line — or
    the code path that reaches it — was removed altogether.
    """
    text = f"QuickClips can take you tomorrow at one. {SENTINEL} Shall I hold it?"
    with caplog.at_level(logging.WARNING, logger="concierge.api"):
        _strip_deliberation(text)

    matches = [r for r in caplog.records if "stripped model deliberation" in r.getMessage()]
    assert len(matches) == 1, "the diagnostic must still fire when deliberation is dropped"
    message = matches[0].getMessage()
    assert "sentences=1" in message
    assert f"chars={len(SENTINEL)}" in message
