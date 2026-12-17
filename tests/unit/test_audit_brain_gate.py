"""The confirmation gate after the audit of 2026-10-14 (bugs A and B).

Driven through the real assembly, as ``test_interrupt_safety`` is: ``create_app`` on a real socket,
the real graph over a checkpointer, and the voice stage's own handlers over the real bridge.

- **A. An abandoned request held a slot and swallowed the next one.** "Book Sharp and Co at three",
  then the caller moved on: the agent cancelled the delegation (or the app closed it), but the run
  carried on, held the slot and armed the gate with nobody listening. The hold stayed, and the
  caller's next request — "find me a dentist" — was met with the restated haircut question and
  never ran. A first proposal its caller never heard is now released by the run that made it.
- **B. At an armed gate, the caller's own words were dropped.** A delegated request answered the
  gate with the agent's paraphrase alone, so "can we do Tuesday?" passed on as "the caller has a
  question about the booking" was a side question, and the Saturday hold stayed. The caller's
  words answer it now; still never as consent.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.api import create_app
from concierge.brain.graph import build_graph
from concierge.tools.backend import CommitOutcomeUnknown
from concierge.transport.delegation import _build_ask_the_concierge_handler
from tests.unit._helpers import binding_for_tests
from tests.unit.test_gate_change_of_course import (
    HELD_DAY,
    SIDE_REPLY,
    _armed,
    _brain,
    _gate_hold,
)
from tests.unit.test_interrupt_safety import (
    CUT_LOG,
    SESSION,
    Brain,
    GatedBackend,
    _bridge,
    _Call,
    _cut,
    _jwt,
    _logged,
    _seen_cut,
    _served,
    _until,
)

UNHEARD_LOG = "never reached its client"


@pytest.fixture(autouse=True)
def _log_turns(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="concierge")


async def _abandoned_proposal(brain: Brain, bridge: Any, caplog: pytest.LogCaptureFixture) -> str:
    """Ask for the haircut, cut the delegation while its hold is being made, let the run finish."""
    brain.backend.hold_gate.clear()
    running = asyncio.create_task(brain.ask(bridge)(_Call(request="book a haircut at three")))
    await _until(brain.backend.in_hold.is_set)
    await _cut(running)
    await _seen_cut(brain, caplog, "hold")
    brain.backend.hold_gate.set()
    await brain.settled()
    assert _logged(caplog, CUT_LOG), "the cut never reached the server"
    (created,) = brain.backend.created
    return created


# --------------------------------------------------------------------------------------
# A: a proposal made after its caller left is released, and the next request runs.
# --------------------------------------------------------------------------------------


async def test_a_hold_proposed_after_its_request_was_abandoned_is_released(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async with _served(Brain()) as brain, _bridge(brain) as bridge:
        created = await _abandoned_proposal(brain, bridge, caplog)

        assert brain.backend.released == [created]
        assert brain.backend.live_holds() == []
        assert brain.backend.commits == []
        assert not brain.state().interrupts, "the gate is still armed"
        assert brain.state().values.get("pending_confirmation") is None
        # The held call has its one answer, saying what happened.
        (answer,) = [m for m in brain.tool_messages() if m.tool_call_id.startswith("call_hold_")]
        assert "never heard" in str(answer.content)
        assert _logged(caplog, UNHEARD_LOG)


async def test_the_callers_next_request_runs_instead_of_the_abandoned_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async with _served(Brain()) as brain, _bridge(brain) as bridge:
        await _abandoned_proposal(brain, bridge, caplog)
        calls = len(brain.model.calls)

        moved_on = _Call(request="what can I book")
        await brain.ask(bridge)(moved_on)
        await brain.settled()

        (spoken,) = moved_on.results
        assert "Geoffrey" not in spoken and HELD_DAY not in spoken, f"restated: {spoken!r}"
        assert len(brain.model.calls) > calls, "the request never reached the agent"
        seen = brain.model.calls[calls]
        assert isinstance(seen[-1], HumanMessage) and seen[-1].content == "what can I book"
        assert brain.backend.commits == []


async def test_a_yes_after_the_abandoned_proposal_books_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The caller never heard what was held, so nothing they say next can commit it."""
    async with _served(Brain()) as brain, _bridge(brain) as bridge:
        await _abandoned_proposal(brain, bridge, caplog)

        await brain.answer(bridge, "yes, book it")(_Call(answer="yes, book it"))
        await brain.settled()

        assert brain.backend.commits == []
        assert brain.backend.live_holds() == []


async def test_a_heard_proposal_is_never_released_when_a_later_turn_is_abandoned(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Only a proposal nobody heard is released: a re-ask cut on its way out is re-stated next
    turn, as before (#175), and the hold the caller is deciding on stays."""
    async with _served(_brain()) as brain, _bridge(brain) as bridge:
        held = await _armed(brain, bridge)

        brain.model.gate.clear()
        running = asyncio.create_task(brain.answer(bridge, "hmm")(_Call(answer="hmm")))
        await _until(lambda: brain.model.thinking > 0)
        await _cut(running)
        await _seen_cut(brain, caplog, "side reply")
        brain.model.gate.set()
        await brain.settled()

        assert brain.backend.released == []
        assert _gate_hold(brain) == held


class _UnknownCommitBackend(GatedBackend):
    """A commit whose outcome the booking system never confirmed."""

    async def confirm_hold(self, principal: Any, hold_id: str, idempotency_key: str) -> Any:
        self.commits.append(idempotency_key)
        self.in_commit.set()
        await self._wait(self.commit_gate, "commit")
        raise CommitOutcomeUnknown("the booking system did not answer")


class _UnknownCommitBrain(Brain):
    def __init__(self) -> None:
        super().__init__()
        self.backend = _UnknownCommitBackend()
        self.graph = build_graph(
            self.backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: self.model
        )
        self.app = create_app(graph=self.graph, backend=self.backend)


async def test_a_commit_of_unknown_outcome_cut_mid_way_is_never_released(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """CommitOutcomeUnknown keeps its meaning: whatever happens to the turn, a hold that may have
    been booked is never released."""
    async with _served(_UnknownCommitBrain()) as brain, _bridge(brain) as bridge:
        proposal = _Call(request="book a haircut at three")
        await brain.ask(bridge)(proposal)
        await brain.settled()
        assert brain.state().interrupts, "precondition: a heard gate"

        brain.backend.commit_gate.clear()
        running = asyncio.create_task(brain.answer(bridge, "yes")(_Call(answer="yes")))
        await _until(brain.backend.in_commit.is_set)
        await _cut(running)
        await _seen_cut(brain, caplog, "commit")
        brain.backend.commit_gate.set()
        await brain.settled()

        assert len(brain.backend.commits) == 1
        assert brain.backend.released == [], "a hold that may have been booked was released"


# --------------------------------------------------------------------------------------
# B: the caller's own words answer an armed gate, never as consent.
# --------------------------------------------------------------------------------------


def _ask_with_words(bridge: Any, said: str) -> Any:
    """The ``ask_the_concierge`` handler with the caller's own transcript of the turn."""

    async def words() -> str:
        return said

    return _build_ask_the_concierge_handler(
        bridge=bridge,
        session_id=SESSION,
        credential=binding_for_tests(token=_jwt()),
        user_location=None,
        caller_timezone=None,
        timeout_seconds=45.0,
        caller_words=words,
    )


PARAPHRASE = "The caller has a question about the booking"
"""What the agent passed on: no day, no change of course — only the caller's words have one."""


async def test_the_callers_own_words_change_course_at_an_armed_gate() -> None:
    async with _served(_brain()) as brain, _bridge(brain) as bridge:
        held = await _armed(brain, bridge)

        delegated = _Call(request=PARAPHRASE)
        await _ask_with_words(bridge, "Can we do Tuesday?")(delegated)
        await brain.settled()

        assert brain.backend.commits == []
        assert brain.backend.released == [held], "the caller's change of course was not heard"
        (spoken,) = delegated.results
        assert SIDE_REPLY not in spoken and "Tuesday" in spoken, spoken
        assert _gate_hold(brain) == brain.backend.created[-1] != held


@pytest.mark.parametrize("said", ["Yes, please book it", "yes", "No"])
async def test_the_callers_own_words_through_a_delegation_are_still_not_a_yes_or_a_no(
    said: str,
) -> None:
    """Delegated is still delegated: only ``submit_gate_answer`` may say yes or no."""
    async with _served(_brain()) as brain, _bridge(brain) as bridge:
        held = await _armed(brain, bridge)

        delegated = _Call(request=PARAPHRASE)
        await _ask_with_words(bridge, said)(delegated)
        await brain.settled()

        assert brain.backend.commits == [] and brain.backend.released == []
        assert _gate_hold(brain) == held
        assert delegated.results == [SIDE_REPLY]
