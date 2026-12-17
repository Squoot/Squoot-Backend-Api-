"""#270: a readback cut before it was heard stays unheard until the caller's words arrive.

Turn N's readback played 40% and the gateway said so on turn N+1, whose transcription failed. That
turn answers with one ask to repeat and used to forget the cut: a bare "yeah" on turn N+2 then met a
readback nobody had fully heard and committed it. These go through the real app, the real graph and
the gateway's headers.
"""

from __future__ import annotations

import pytest

from concierge.api.turns import ThreadRuns

from .test_relay_turns import CUT_40, CUT_95, FAILED, _armed, _committed, log  # noqa: F401


@pytest.mark.parametrize("second", [None, CUT_95])
def test_a_bare_yes_after_a_cut_readback_and_a_failed_transcription_is_restated(log, second):  # noqa: F811
    brain, _ = _armed()
    brain.say("", {**FAILED, **CUT_40})

    answered = brain.say("yeah", second)

    assert not _committed(answered), "a bare yeah committed over a readback heard 40%"
    assert len(log.events(event="gate_restated")) == 1, "the question is restated once"


def test_the_carried_cut_survives_two_failed_transcriptions() -> None:
    brain, _ = _armed()
    brain.say("", {**FAILED, **CUT_40})
    brain.say("", FAILED)

    assert not _committed(brain.say("yeah"))


def test_an_explicit_yes_still_commits_after_a_cut_readback_and_a_failed_transcription() -> None:
    brain, _ = _armed()
    brain.say("", {**FAILED, **CUT_40})

    answered = brain.say("yes, book it")

    assert _committed(answered)


def test_a_restated_readback_heard_in_full_is_answered_by_the_next_bare_yes() -> None:
    """The restatement is once: carrying the fact does not trap the caller."""
    brain, _ = _armed()
    brain.say("", {**FAILED, **CUT_40})
    assert not _committed(brain.say("yeah"))

    assert _committed(brain.say("yeah"))


def test_a_cut_that_was_heard_is_not_carried(log) -> None:  # noqa: F811
    brain, _ = _armed()
    brain.say("", {**FAILED, **CUT_95})

    assert _committed(brain.say("yeah"))


# --- the turn's "asked" mark is not kept when the turn fails part-way (api/turns.py) ---------------


async def _turn_events(runs: ThreadRuns, thread: str, turn) -> None:
    import asyncio

    queue: asyncio.Queue = asyncio.Queue()

    class _Here:
        present = True
        started = False

    await runs._drive(thread, turn, queue, _Here(), object())


async def test_a_turn_that_fails_part_way_leaves_nothing_known_of_what_it_asked() -> None:
    runs = ThreadRuns()

    async def confirmed(_unheard):
        yield {"event": "confirm", "data": "{}"}

    async def broke(_unheard):
        raise RuntimeError("model gone")
        yield {}  # pragma: no cover

    await _turn_events(runs, "t1", confirmed)
    assert runs.last_reply_asked("t1") is True

    with pytest.raises(RuntimeError):
        await _turn_events(runs, "t1", broke)

    assert runs.last_reply_asked("t1") is None, "a failed turn must not leave the old mark standing"
