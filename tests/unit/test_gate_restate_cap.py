"""An armed gate is re-stated over a barge-in once per hold, then the caller's words are read.

On the 2026-11-27 dev calls (d3a555, e1f788) the Go voice gateway sent
``previous_turn_interrupted=true`` whenever the caller pressed during reply audio. Each such turn
re-emitted the full readback and ended without reading the caller's words; the caller talked over
the long readback again, the flag was set again, and the gate looped — nine ``gate_restated`` in
two calls, and only taps ever committed. A re-statement never resumed the interrupt, so it never
counted toward the unclear cap either.

Now the first barge-in over a readback still re-states it (the safety rule: the utterance that
caused a barge-in must not answer a question the caller may not have heard), and the restatement is
recorded in the thread's checkpoint against the hold. The next interrupted turn's words resume the
gate and ``classify_confirmation`` judges them exactly as it judges any answer — nothing about
consent is loosened.

On 2026-11-30 (dev calls 2e96e60c, 1d43ecdf) even the first restatement cost a booking a second
yes: "Yes, go ahead and book it" over the readback's tail was thrown away. A yes that says to act
now answers the gate over a barge-in at once; a bare "yes"/"yeah" (which may answer the question
before) is still re-stated over once. Driven through the real app over the real graph and stub
backend.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

import concierge.observability.conversation_log as conversation_log_module
from concierge.api import _must_restate_gate, create_app
from concierge.brain.graph import build_graph
from concierge.tools.backend import StubBackend
from tests.unit._a2ui import card_kinds
from tests.unit._helpers import RecordingConversationLog
from tests.unit.test_api import HOLD_CALL, NOW, _events, _jwt

HEADERS = {"Authorization": f"Bearer {_jwt()}"}
INTERRUPTED = {"X-Previous-Turn-Interrupted": "true"}
SECOND_HOLD = {**HOLD_CALL, "id": "call_hold_2"}


class CountingModel:
    """Scripted replies, counting every call: a re-statement must make none."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.calls += 1
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else?")


class _Brain:
    """One app over one graph; ``restart`` builds a new graph and app over the same checkpoints,
    as a new task (or a redeploy) serving the next turn would."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self.model = CountingModel(responses)
        self.backend = StubBackend(now=NOW)
        self.saver = InMemorySaver()
        self.client = self._build()

    def _build(self) -> TestClient:
        graph = build_graph(
            self.backend, checkpointer=self.saver, model_factory=lambda tier, tools: self.model
        )
        return TestClient(create_app(graph=graph, backend=self.backend))

    def restart(self) -> None:
        self.client = self._build()

    def say(self, words: str, *, interrupted: bool = False, session: str = "s1") -> list:
        headers = HEADERS | (INTERRUPTED if interrupted else {})
        return _events(self.client, headers, {"session_id": session, "message": words})


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> RecordingConversationLog:
    recording = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", recording)
    return recording


def _committed(events: list) -> bool:
    return "BookingSummary" in card_kinds([d for e, d in events if e == "action"])


def _confirm(events: list) -> dict:
    return next(d for e, d in events if e == "confirm")


@pytest.mark.parametrize(
    "words",
    [
        "Yes, go ahead and book it.",
        "Yes, go ahead and add me to the waitlist.",
        "Yes, book it",
        "go ahead",
    ],
)
def test_a_yes_that_says_to_act_over_a_barge_in_commits_at_once(
    log: RecordingConversationLog, words: str
) -> None:
    """2026-11-30 dev calls 2e96e60c and 1d43ecdf: the caller pressed over the readback's tail and
    said "Yes, go ahead and book it"; it was thrown away for a restatement and they had to say yes
    again. A bare "yeah" is still re-stated over once (the test below)."""
    brain = _Brain([AIMessage(content="", tool_calls=[HOLD_CALL])])
    proposed = _confirm(brain.say("book a Men's Haircut at 3pm"))

    answered = brain.say(words, interrupted=True)

    assert _committed(answered), f"a clear yes over a barge-in did not commit: {answered}"
    assert not log.events(event="gate_restated")
    [waived] = log.events(event="restate_waived")
    assert (waived["reason"], waived["hold_id"]) == ("clear_yes", proposed["hold_id"])
    [verdict] = log.events(event="gate_verdict")
    assert (verdict["verdict"], verdict["via"]) == ("yes", "words")
    assert brain.model.calls == 2


def test_the_second_interrupted_bare_yes_is_asked_short_and_the_first_is_restated(
    log: RecordingConversationLog,
) -> None:
    brain = _Brain([AIMessage(content="", tool_calls=[HOLD_CALL])])
    proposed = _confirm(brain.say("book a Men's Haircut at 3pm"))
    assert brain.model.calls == 1

    # The first barge-in over the readback, a bare "yeah": re-stated, the words never read.
    first = brain.say("yeah", interrupted=True)
    assert not _committed(first), first
    assert {k: v for k, v in _confirm(first).items() if k != "restated"} == proposed
    assert brain.model.calls == 1, "a re-statement must not call the model"
    assert not log.events(event="gate_verdict")
    [restated] = log.events(event="gate_restated")
    assert restated["reason"] == "previous_turn_interrupted"
    assert restated["hold_id"] == proposed["hold_id"]
    assert restated["restates"] == 1

    # Pressed over the restatement too, with a bare "yes": the readback is not said a third time
    # and the yes does not commit. One short question asks it instead (#270); the caller's yes
    # that says to act commits.
    second = brain.say("yes", interrupted=True)
    assert not _committed(second), f"a bare yes over a twice-cut readback committed: {second}"
    question = _confirm(second)["speak"]
    assert question.startswith("Should I book") and question.endswith("Please answer yes or no.")
    assert brain.model.calls == 1, "the short question is composed, not generated"
    assert len(log.events(event="gate_restated")) == 1
    [asked] = log.events(event="gate_short_question")
    assert asked["hold_id"] == proposed["hold_id"]
    assert not log.events(event="gate_verdict")

    third = brain.say("yes, book it", interrupted=True)
    assert _committed(third), f"an explicit yes did not commit: {third}"
    [verdict] = log.events(event="gate_verdict")
    assert (verdict["verdict"], verdict["via"]) == ("yes", "words")
    # Proposal, then the reply after the commit: nothing else reached the model.
    assert brain.model.calls == 2


def test_the_restatement_is_remembered_by_the_checkpoint_not_the_process(
    log: RecordingConversationLog,
) -> None:
    """A new graph and app over the same checkpoints (another task, a redeploy) still knows the
    caller has had their one restatement."""
    brain = _Brain([AIMessage(content="", tool_calls=[HOLD_CALL])])
    brain.say("book a Men's Haircut at 3pm")
    assert not _committed(brain.say("yeah", interrupted=True))

    brain.restart()

    # The count is in the checkpoint: the new process asks the short question, not the readback.
    asked = brain.say("yes", interrupted=True)
    assert not _committed(asked)
    assert _confirm(asked)["speak"].endswith("Please answer yes or no.")
    assert len(log.events(event="gate_restated")) == 1

    brain.restart()

    assert _committed(brain.say("yes, book it", interrupted=True))


def test_after_the_cap_the_words_are_still_judged_as_any_answer_is(
    log: RecordingConversationLog,
) -> None:
    """The cap only lets the words be read. A qualified yes is still not consent, and the gate
    stays armed for a clear answer."""
    brain = _Brain([AIMessage(content="", tool_calls=[HOLD_CALL])])
    brain.say("book a Men's Haircut at 3pm")
    brain.say("yeah", interrupted=True)

    hedged = brain.say("Yeah, but hang on", interrupted=True)
    assert not _committed(hedged), hedged
    [verdict] = log.events(event="gate_verdict")
    assert verdict["verdict"] == "unclear"
    assert len(log.events(event="gate_restated")) == 1

    assert _committed(brain.say("yes"))


def test_a_restatement_does_not_count_toward_the_unclear_cap(
    log: RecordingConversationLog,
) -> None:
    """Three unclear answers are tolerated before the hold is released; a restatement is not one
    of them, so after it the caller still has all three and their fourth answer commits."""
    brain = _Brain([AIMessage(content="", tool_calls=[HOLD_CALL])])
    brain.say("book a Men's Haircut at 3pm")
    brain.say("yeah", interrupted=True)
    for _ in range(3):
        assert not _committed(brain.say("hmm"))

    assert _committed(brain.say("yes"))
    assert not log.events(event="hold_released")


def test_each_new_hold_gets_its_own_restatement(log: RecordingConversationLog) -> None:
    brain = _Brain(
        [
            AIMessage(content="", tool_calls=[HOLD_CALL]),
            AIMessage(content="No problem, nothing was booked."),
            AIMessage(content="", tool_calls=[SECOND_HOLD]),
        ]
    )
    first = _confirm(brain.say("book a Men's Haircut at 3pm"))
    brain.say("yeah", interrupted=True)  # restated
    assert not _committed(brain.say("no", interrupted=True))  # read: declined

    second = _confirm(brain.say("try again then"))
    assert second["hold_id"] != first["hold_id"]
    again = brain.say("yeah", interrupted=True)
    assert not _committed(again), again
    restated = log.events(event="gate_restated")
    assert [r["hold_id"] for r in restated] == [first["hold_id"], second["hold_id"]]
    assert [r["restates"] for r in restated] == [1, 1]


@pytest.mark.parametrize(
    ("tapped", "interrupted", "restates", "gate_unheard", "restate"),
    [
        (False, False, 0, False, False),
        (False, True, 0, False, True),  # the first barge-in over the readback
        (False, True, 1, False, False),  # once re-stated, the words are read
        (True, True, 0, False, False),  # a tap is never withheld
        (False, False, 1, True, True),  # a question that never reached the client at all
        (False, True, 3, True, True),
        (True, False, 0, True, False),
    ],
)
@pytest.mark.parametrize("clear_yes", [False, True])
def test_the_restate_rule(
    tapped: bool,
    interrupted: bool,
    restates: int,
    gate_unheard: bool,
    restate: bool,
    clear_yes: bool,
) -> None:
    """Only a barge-in is capped, and a clear yes is never re-stated over one. A gate whose
    question was never delivered to the client is re-stated however often that happens, yes or
    not: nobody heard it, and nothing a caller says can answer it yet."""
    expected = restate and (gate_unheard or not clear_yes)
    assert (
        _must_restate_gate(
            tapped,
            interrupted,
            restates=restates,
            gate_unheard=gate_unheard,
            clear_yes=clear_yes,
        )
        is expected
    )
