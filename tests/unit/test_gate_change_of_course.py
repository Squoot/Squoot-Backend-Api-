"""A change of course at the confirmation gate (problems 7 and 9 of the 2026-10-09 dev call).

Driven through the real assembly, as ``test_interrupt_safety`` is: ``create_app`` on a real socket,
the real graph over a checkpointer, and the voice stage's own ``ask_the_concierge`` and
``submit_gate_answer`` handlers over the real :class:`~concierge.transport.bridge.BrainBridge`. Only
the model and the booking backend are stand-ins, and the model checks every history it is sent
against the Converse contract, so a held call answered twice (or never) fails here as it would on
Bedrock.

- **P7.** "Actually make it Tuesday instead", said to "Shall I book you in for … Saturday …?", was
  UNCLEAR: the caller heard "Sorry, was that a yes?", the Saturday hold stayed open until a fourth
  unclear answer, and the caller's words never reached the agent, so after a "no" (or the cap)
  they had to say Tuesday again. And the realtime agent's own paraphrase, sent through
  ``ask_the_concierge``, answered the gate as if the caller had said it.
- **P9.** A gate re-stated because the caller never heard it replayed the last saved question, so
  after one unclear answer the "re-statement" was "Sorry, was that a yes?" instead of the action.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from concierge.brain import graph
from concierge.transport.gate_answer import VerbatimTranscriptTracker, _build_gate_answer_handler
from tests.unit._caller_picked import caller_picked
from tests.unit._helpers import binding_for_tests
from tests.unit.test_interrupt_safety import (
    CUT_LOG,
    Brain,
    ConverseModel,
    _bridge,
    _Call,
    _cut,
    _hold_call,
    _jwt,
    _logged,
    _seen_cut,
    _served,
    _until,
)

SIDE_REPLY = "Sorry, was that a yes?"
RESTATE_LOG = "re-stating"
# The venue keeps Brisbane time: the first proposal ("at three", UTC) reads back as Saturday the
# eighteenth at one in the morning, and this one as Tuesday the twenty-first at ten.
HELD_DAY = "Saturday"
TUESDAY = datetime(2026, 7, 21, 0, 0, tzinfo=UTC)


def _tuesday_hold_call(call_id: str) -> dict[str, Any]:
    return {
        "name": "hold_create_booking",
        "args": {
            "business_id": "biz_salon_1",
            "service": "Men's Haircut",
            "staff_name": "Geoffrey",
            "start_at": TUESDAY.isoformat(),
            "location_id": "loc_bne_valley",
        },
        "id": call_id,
        "type": "tool_call",
    }


class CourseModel(ConverseModel):
    """``ConverseModel``, plus: a caller turn that names Tuesday proposes the haircut on Tuesday.

    That is what a real model does with "make it Tuesday instead" once it can see the words, so a
    Tuesday proposal is the proof the caller's words reached the agent as their turn."""

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        reply = await super().ainvoke(messages, config, **kwargs)
        last = self.calls[-1][-1]
        if isinstance(last, HumanMessage) and "tuesday" in str(last.content).lower():
            return AIMessage(
                content="", tool_calls=[_tuesday_hold_call(f"call_tue_{len(self.calls)}")]
            )
        return reply


def _brain() -> Brain:
    brain = Brain()
    brain.model = CourseModel()  # the graph's model factory reads this on every call
    return brain


def _seed_caller_picks(brain: Brain) -> None:
    """The taps a caller made before the delegation: the service and the Saturday time the model
    first proposes, and the Tuesday time it proposes once the caller changes course. The voice
    agent's paraphrase is not the caller's words (the hold guard), so the evidence is a thread's
    taps, as it is for a real caller who picked from the cards."""
    picked = [
        *caller_picked(_hold_call("call_hold_x", 15)),
        *caller_picked(_tuesday_hold_call("call_tue_x")),
    ]
    brain.graph.update_state(brain.config(), {"messages": picked, "pending_confirmation": None})


async def _armed(brain: Brain, bridge: Any) -> str:
    """Propose the Saturday haircut and return its hold id: the gate is armed and its question was
    heard (the delegation's result carried it)."""
    _seed_caller_picks(brain)
    proposal = _Call(request="book a haircut at three")
    await brain.ask(bridge)(proposal)
    await brain.settled()
    (question,) = proposal.results
    assert HELD_DAY in question and "Geoffrey" in question, question
    (hold_id,) = brain.backend.created
    assert _gate_hold(brain) == hold_id
    return hold_id


def _gate_hold(brain: Brain) -> str | None:
    """The hold the thread's armed gate asks about, or None when no gate is armed."""
    interrupts = brain.state().interrupts
    assert len(interrupts) <= 1, "more than one interrupt live on the thread"
    return interrupts[0].value["hold_id"] if interrupts else None


def _held_call_id(brain: Brain, hold_index: int = 0) -> str:
    calls = [
        call["id"]
        for m in brain.state().values["messages"]
        if isinstance(m, AIMessage)
        for call in m.tool_calls
        if call["name"] == "hold_create_booking"
    ]
    return calls[hold_index]


def _answers_to(brain: Brain, call_id: str) -> list[str]:
    return [str(m.content) for m in brain.tool_messages() if m.tool_call_id == call_id]


@pytest.fixture(autouse=True)
def _log_turns(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="concierge")


# --------------------------------------------------------------------------------------
# P7: a new request said at the gate releases the hold and becomes the caller's turn.
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "said",
    [
        "Actually make it Tuesday instead",  # UNCLEAR before: "Sorry, was that a yes?"
        "Can we do Tuesday?",  # UNCLEAR before
        "No, make it Tuesday",  # NO before: released, but the agent never heard "Tuesday"
        "Yes, book it for Tuesday",  # YES before: committed the SATURDAY hold
    ],
)
async def test_p7_a_change_of_course_releases_the_hold_and_the_agent_acts_on_it(said: str) -> None:
    async with _served(_brain()) as brain, _bridge(brain) as bridge:
        held = await _armed(brain, bridge)
        held_call = _held_call_id(brain)
        calls = len(brain.model.calls)

        answer = _Call(answer=said)
        await brain.answer(bridge, said)(answer)
        await brain.settled()

        assert brain.backend.commits == [], "a change of course committed the held booking"
        assert brain.backend.released == [held]
        (spoken,) = answer.results
        assert "Tuesday" in spoken and SIDE_REPLY not in spoken, spoken
        # The agent acted at once: ONE model call, the one that proposed Tuesday, and it was handed
        # the caller's own words as their turn, after the held call's single answer.
        assert len(brain.model.calls) == calls + 1
        seen = brain.model.calls[-1]
        assert isinstance(seen[-1], HumanMessage) and seen[-1].content == said
        (outcome,) = _answers_to(brain, held_call)
        assert "released" in outcome and "Nothing was booked" in outcome, outcome
        # One gate live, and it is the new one.
        assert _gate_hold(brain) == brain.backend.created[-1] != held


async def test_p7_a_mumble_is_still_re_asked_and_keeps_the_hold_until_the_caller_changes_course() -> (
    None
):
    """Fail closed: an answer that carries nothing new is still the short re-ask, and the hold
    stays. The re-ask's model call is not replayed when the next answer resumes the gate."""
    async with _served(_brain()) as brain, _bridge(brain) as bridge:
        held = await _armed(brain, bridge)
        calls = len(brain.model.calls)

        mumble = _Call(answer="hmm")
        await brain.answer(bridge, "hmm")(mumble)
        await brain.settled()
        assert mumble.results == [SIDE_REPLY]
        assert brain.backend.released == [] and _gate_hold(brain) == held
        assert len(brain.model.calls) == calls + 1, "one side reply"

        change = _Call(answer="Tuesday instead")
        await brain.answer(bridge, "Tuesday instead")(change)
        await brain.settled()
        assert brain.backend.released == [held] and brain.backend.commits == []
        (spoken,) = change.results
        assert "Tuesday" in spoken, spoken
        # The Tuesday proposal only: the side reply was not made again on the replay.
        assert len(brain.model.calls) == calls + 2


# --------------------------------------------------------------------------------------
# P7: the realtime agent's paraphrase never answers an armed gate.
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "paraphrase",
    [
        "Yes, please go ahead and book it",  # committed before
        "No, cancel it",  # released before
        "What's the weather like today?",  # EC-010: unrelated, the gate stays armed
    ],
)
async def test_p7_an_agent_paraphrase_never_answers_an_armed_gate(paraphrase: str) -> None:
    """Neither a yes nor a no: the hold stays and the gate asks again, as for any answer it cannot
    read. The caller's own yes, through ``submit_gate_answer``, then commits it once."""
    async with _served(_brain()) as brain, _bridge(brain) as bridge:
        held = await _armed(brain, bridge)
        calls = len(brain.model.calls)

        delegated = _Call(request=paraphrase)
        await brain.ask(bridge)(delegated)
        await brain.settled()

        assert brain.backend.commits == [] and brain.backend.released == []
        assert _gate_hold(brain) == held
        assert delegated.results == [SIDE_REPLY]
        assert len(brain.model.calls) == calls + 1, "one side reply"

        await brain.answer(bridge, "yes")(_Call(answer="yes"))
        await brain.settled()
        assert len(brain.backend.commits) == 1
        assert _gate_hold(brain) is None
        # The commit's agent turn only: the paraphrase's side reply was not made again on replay.
        assert len(brain.model.calls) == calls + 2


async def test_p7_an_agent_paraphrase_that_asks_for_something_else_releases_and_acts() -> None:
    async with _served(_brain()) as brain, _bridge(brain) as bridge:
        held = await _armed(brain, bridge)
        calls = len(brain.model.calls)

        delegated = _Call(request="I'd like Tuesday instead")
        await brain.ask(bridge)(delegated)
        await brain.settled()

        assert brain.backend.commits == [] and brain.backend.released == [held]
        (spoken,) = delegated.results
        assert "Tuesday" in spoken and SIDE_REPLY not in spoken, spoken
        assert len(brain.model.calls) == calls + 1
        seen = brain.model.calls[-1]
        assert isinstance(seen[-1], HumanMessage) and seen[-1].content == "I'd like Tuesday instead"
        assert _gate_hold(brain) == brain.backend.created[-1] != held


# --------------------------------------------------------------------------------------
# P9: a gate re-stated for a caller who never heard it speaks the action, not the re-ask.
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("unheard_by", ["barge_in", "undelivered"])
async def test_p9_a_gate_restated_after_an_unclear_answer_speaks_the_action(
    unheard_by: str, caplog: pytest.LogCaptureFixture
) -> None:
    async with _served(_brain()) as brain, _bridge(brain) as bridge:
        held = await _armed(brain, bridge)

        if unheard_by == "barge_in":
            # The caller heard the re-ask, then pressed over the next thing said: the voice stage
            # reports the barge-in with their answer (FR-017).
            await brain.answer(bridge, "hmm")(_Call(answer="hmm"))
            await brain.settled()
            tracker = VerbatimTranscriptTracker()
            tracker.record("yes")
            tracker.mark_interrupted()
            answer = _build_gate_answer_handler(
                bridge=bridge,
                session_id="pc-voice-1",
                credential=binding_for_tests(token=_jwt()),
                tracker=tracker,
                user_location=None,
            )
        else:
            # The re-ask itself never reached the caller: its turn was cut while the side reply was
            # being written (#175 re-states a gate whose question was not delivered).
            brain.model.gate.clear()
            running = asyncio.create_task(brain.answer(bridge, "hmm")(_Call(answer="hmm")))
            await _until(lambda: brain.model.thinking > 0)
            await _cut(running)
            await _seen_cut(brain, caplog, "side reply")
            assert _logged(caplog, CUT_LOG), "the cut never reached the server"
            brain.model.gate.set()
            await brain.settled()
            answer = brain.answer(bridge, "yes")

        turn = _Call(answer="yes")
        await answer(turn)
        await brain.settled()

        assert _logged(caplog, RESTATE_LOG), "the gate was answered, not re-stated"
        assert brain.backend.commits == []
        (spoken,) = turn.results
        assert "Geoffrey" in spoken and HELD_DAY in spoken, f"not the action: {spoken!r}"
        assert SIDE_REPLY not in spoken
        assert _gate_hold(brain) == held

        # Heard now, the caller's yes commits it.
        await brain.answer(bridge, "yes")(_Call(answer="yes"))
        await brain.settled()
        assert len(brain.backend.commits) == 1


# --------------------------------------------------------------------------------------
# The detection rule, pinned.
# --------------------------------------------------------------------------------------

READBACK = (
    "Shall I book you in for a Men's Haircut with Geoffrey at Valley Barbers on Friday the "
    "seventeenth at three in the afternoon, forty-five Australian dollars?"
)


@pytest.mark.parametrize(
    "said",
    [
        "Actually make it Tuesday instead",
        "Tuesday instead",
        "Can we do Tuesday?",
        "No, make it Tuesday",
        "Yes, book it for Tuesday",
        "Yes book it at 4pm",
        "How about four?",
        "Can we do 10:30?",
        "half past three",
        "the 21st",
        "Tomorrow?",
        "next week",
        "Is there anything later?",
        "Something earlier",
        "With someone else",
        "The other salon",
        "A different barber",
        "Can I move it to the morning?",
        "Let's change the time",
        "I'd rather not, Saturday",
        "I'd prefer Monday",
        # "what about" and "how about" propose; they are not questions about something.
        "No, what about Tuesday?",
        "Yeah, how about Monday?",
        # A course-change word counts at any length, and in a question.
        "What other times have you got?",
        "Um, I was thinking, if it's all the same to you, could we do it a bit later in the day?",
        # Curly apostrophes, as the transcription model writes them.
        "Let’s make it Wednesday",
    ],
)
def test_an_answer_that_asks_for_another_time_or_a_change_carries_a_new_request(said: str) -> None:
    assert graph.carries_new_request(said, READBACK)


@pytest.mark.parametrize(
    "said",
    [
        "",
        "hmm",
        "um, uh",
        "what?",
        "Sorry?",
        "yes",
        "yeah go ahead",
        "Yes please, book it",
        "no",
        "no thanks",
        "nope, cancel it",
        "How much is it?",
        "Who is Geoffrey?",
        # Echoes of the readback: the same day, date, hour, part of day or price.
        "Is that Friday?",
        "Friday at three, yes",
        "Friday at 3pm?",
        "3:00 is fine",
        "the 17th?",
        "In the afternoon?",
        "Is it forty five dollars?",
        # "one" is a pronoun far more often than an hour; "45" is a price, not a clock.
        "That one, yes",
        "Is it 45?",
        # A question ABOUT a day is not a booking for it (EC-010: the gate stays armed).
        "What's the weather like today?",
        "Yeah, what have I got on Monday?",
        "When does it close on Sunday?",
        # A day said in passing in a long answer is conversation, not a request (2026-08-25).
        "Yeah. Then if it's a proposition, you say, would you like me to add the wait list "
        "tomorrow at this time for the haircut? So be explicit about what you're doing.",
        # "actually" opens a yes as often as a change; the change is caught by what follows.
        "Actually, yes",
        # Known gap, by design: a venue or person named without a course-change word.
        "With Sarah",
    ],
)
def test_an_answer_that_names_nothing_new_carries_no_new_request(said: str) -> None:
    assert not graph.carries_new_request(said, READBACK)


def test_a_tap_or_any_non_text_answer_carries_no_new_request() -> None:
    assert not graph.carries_new_request({"confirmed": True}, READBACK)
    assert not graph.carries_new_request({"confirmed": False}, READBACK)
    assert not graph.carries_new_request({"session_ended": True}, READBACK)
    assert not graph.carries_new_request(None, READBACK)
    assert not graph.carries_new_request(42, READBACK)
    # A typed answer arriving in the structured shape is read as its text, as is the agent's own.
    assert graph.carries_new_request({"text": "Tuesday instead"}, READBACK)
    assert graph.carries_new_request(graph.delegated_answer("Tuesday instead"), READBACK)


def test_the_agents_own_words_are_never_a_yes_or_a_no() -> None:
    for said in ("yes", "Yes, please go ahead and book it", "no", "cancel it"):
        assert graph._decide(graph.delegated_answer(said)) is graph.Confirmation.UNCLEAR
        assert graph._decide(said) is not graph.Confirmation.UNCLEAR  # positive control


def test_a_yes_that_names_another_day_is_yes_to_the_classifier_and_new_to_the_gate() -> None:
    """Why the gate checks for a new request before it commits: the classifier reads consent in
    "yes, book it" and cannot see that the day is not the one read back."""
    assert graph.classify_confirmation("Yes, book it for Tuesday").value == "yes"
    assert graph.carries_new_request("Yes, book it for Tuesday", READBACK)
    assert not graph.carries_new_request("Yes, book it for Friday", READBACK)
