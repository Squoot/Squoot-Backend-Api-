"""A bare yes never commits over a readback that was not fully heard (#270).

The mark that a readback was cut lives with the gate in the checkpoint, so it survives a restart and
a second task; after the one restatement the brain asks one short yes/no question instead of the
whole readback again. Through the real app, graph and gateway headers.
"""

from __future__ import annotations

from .test_relay_turns import (  # noqa: F401
    CUT_40,
    CUT_95,
    FAILED,
    _armed,
    _committed,
    _confirm,
    _spoken,
    log,
)


def _short_question(events: list) -> str:
    return _confirm(events)["speak"]


def test_cut_then_the_restatement_cut_then_a_bare_yes_does_not_commit() -> None:
    brain, _ = _armed()
    brain.say("yeah", CUT_40)  # restated once
    asked = brain.say("yeah", CUT_40)  # the restatement cut as well

    assert not _committed(asked)
    question = _short_question(asked)
    assert "haircut" in question.lower() and "yes or no" in question.lower()
    assert brain.backend._holds, "the hold stays open"


def test_cut_then_the_restatement_cut_then_an_explicit_yes_commits() -> None:
    brain, _ = _armed()
    brain.say("yeah", CUT_40)
    brain.say("yeah", CUT_40)

    assert _committed(brain.say("yes, book it", CUT_40))


def test_a_bare_yes_to_the_short_question_commits_when_it_was_heard() -> None:
    brain, _ = _armed()
    brain.say("yeah", CUT_40)
    brain.say("yeah", CUT_40)

    assert _committed(brain.say("yeah", CUT_95))


def test_a_bare_yes_to_the_short_question_does_not_commit_when_it_was_cut_too() -> None:
    brain, _ = _armed()
    brain.say("yeah", CUT_40)
    brain.say("yeah", CUT_40)
    again = brain.say("yeah", CUT_40)

    assert not _committed(again)
    assert "yes or no" in _short_question(again).lower()


def test_a_no_over_the_capped_cut_readback_is_still_a_no() -> None:
    brain, _ = _armed()
    brain.say("yeah", CUT_40)
    answered = brain.say("no", CUT_40)
    assert not _committed(answered)
    assert not brain.backend._holds, "a no releases the hold"


def test_the_restatement_count_and_the_short_question_survive_a_restart() -> None:
    brain, _ = _armed()
    brain.say("yeah", CUT_40)
    brain.restart()

    asked = brain.say("yeah", CUT_40)

    assert not _committed(asked)
    assert "yes or no" in _short_question(asked).lower()


def test_the_carried_cut_survives_a_restart_after_a_failed_transcription() -> None:
    brain, _ = _armed()
    brain.say("", {**FAILED, **CUT_40})
    brain.restart()

    # The new process knows nothing of the cut, and the header on this turn only describes the ask
    # to repeat: a bare yes is still over a readback nobody heard.
    assert not _committed(brain.say("yeah", CUT_95))


def test_the_carried_cut_survives_a_restart_between_two_failed_transcriptions() -> None:
    brain, _ = _armed()
    brain.say("", {**FAILED, **CUT_40})
    brain.restart()
    brain.say("", FAILED)
    brain.restart()

    assert not _committed(brain.say("yeah"))


def test_an_explicit_yes_after_a_restart_still_commits() -> None:
    brain, _ = _armed()
    brain.say("", {**FAILED, **CUT_40})
    brain.restart()

    assert _committed(brain.say("yes, book it"))


def test_a_failed_transcription_with_a_heard_readback_carries_nothing_across_a_restart() -> None:
    brain, _ = _armed()
    brain.say("", {**FAILED, **CUT_95})
    brain.restart()

    assert _committed(brain.say("yeah"))


def test_a_failed_transcription_costs_no_model_call() -> None:
    brain, _ = _armed()
    before = brain.model.calls
    brain.say("", {**FAILED, **CUT_40})
    brain.say("", FAILED)

    assert brain.model.calls - before <= 2, "the ask to repeat is the only model use"


def test_the_short_question_is_the_gates_spoken_sentence_and_costs_no_model_call() -> None:
    brain, _ = _armed()
    brain.say("yeah", CUT_40)
    before = brain.model.calls

    asked = brain.say("yeah", CUT_40)

    assert brain.model.calls == before, "the question is composed from the hold, not generated"
    spoken = _confirm(asked)["speak"]
    assert spoken.startswith("Should I book") and spoken.endswith("Please answer yes or no.")
    assert "readback_unheard" not in _confirm(asked), "the mark is never on the wire"


def test_the_mark_is_gone_once_the_gate_asks_anew() -> None:
    """A restatement is a new reply: its own cut fact, not the old mark, decides what is heard."""
    brain, _ = _armed()
    brain.say("", {**FAILED, **CUT_40})
    brain.say("yeah")  # restated: the mark goes with the old reply
    brain.restart()

    assert _committed(brain.say("yeah")), "the restated readback was heard (no cut fact)"
