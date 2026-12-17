"""A hold that ran out is never approved, and a lapsed payment offers to hold again (#274).

Feature ``voice-gateway-relay-only``, ai surface: after ``window_lapsed`` the turn used to end on
a fixed line that never offered to hold again, and a yes after the hold's ``expires_at`` re-sent
the approval request for a dead hold. Through the real graph (``build_graph``, a scripted model, a
spy backend whose clock the test moves), asserting COUNTS: LangGraph replays ``confirm`` on resume.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from concierge.tools.prepaid import (
    PAYMENT_OUTCOME_MARK,
    PAYMENT_REASONS,
    hold_lapsed_sentence,
    not_paid_sentence,
)

from .test_confirm_outcomes import NOW, _answer, _answers
from .test_payment_report import ReportBackend, _held, _last_reply, _report, claims_booking
from .test_prepaid_gate import _due


def _after(backend: ReportBackend, delta: timedelta) -> None:
    """Move the stub's clock, so a hold made at NOW is read at NOW + ``delta``."""
    backend._fixed_now = NOW + delta


def test_the_lapsed_sentences_say_nothing_was_booked_and_offer_to_continue() -> None:
    said = hold_lapsed_sentence()
    assert "ran out" in said and "nothing was booked" in said and "hold it again" in said
    assert not claims_booking(said)
    assert "hold it again" in not_paid_sentence("window_lapsed")
    assert "another time" in not_paid_sentence("slot_unavailable")
    for reason in (r for r in PAYMENT_REASONS if r not in ("window_lapsed", "slot_unavailable")):
        assert "again" not in not_paid_sentence(reason), reason
        assert "another time" not in not_paid_sentence(reason), reason
    for reason in (*PAYMENT_REASONS, None):
        assert not claims_booking(not_paid_sentence(reason))
        assert "did not go through" in not_paid_sentence(reason)


@pytest.mark.parametrize("reason", ["window_lapsed", "slot_unavailable"])
async def test_a_lapsed_payment_report_ends_the_turn_on_a_line_that_offers_the_next_step(
    reason: str,
) -> None:
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, model, graph = await _held(backend, f"u1:x274:{reason}", "text")
    model_calls = model.calls

    result = await _answer(graph, config, _report(hold_id, "not_paid", reason))

    said = str(_last_reply(result).content)
    assert said == not_paid_sentence(reason)
    assert "again" in said or "another time" in said
    assert backend.count("release_hold") == 1 and backend.count("confirm_hold") == 0
    assert model.calls == model_calls
    assert len(_answers(result)) == 1


async def test_a_yes_after_the_hold_ran_out_does_not_send_the_approval_again() -> None:
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, model, graph = await _held(backend, "u1:x274:expired", "text")
    model_calls, quotes = model.calls, backend.count("prepayment_quote")
    _after(backend, timedelta(hours=1))

    result = await _answer(graph, config, "yes please")

    assert "__interrupt__" not in result  # no approval request, no live gate for a dead hold
    reply = result["messages"][-1]
    assert isinstance(reply, AIMessage)
    assert reply.additional_kwargs.get(PAYMENT_OUTCOME_MARK) is True
    assert str(reply.content) == hold_lapsed_sentence()
    assert backend.count("release_hold") == 1  # freed exactly once, quietly
    assert backend.count("confirm_hold") == 0 and backend.count("create_hold") == 1
    assert backend.count("prepayment_quote") == quotes  # nothing asked of the backend for it
    assert model.calls == model_calls  # a fixed line: no model call that could propose a hold
    assert len(_answers(result)) == 1  # the held call is answered exactly once
    state = await graph.aget_state(config)
    assert state.values["pending_confirmation"] is None and not state.next
    assert hold_id  # the hold the line is about


async def test_a_yes_after_the_hold_ran_out_leaves_the_thread_able_to_hold_again() -> None:
    backend = ReportBackend(_due(20.0, 40.0))
    _hold_id, config, model, graph = await _held(backend, "u1:x274:again", "text")
    _after(backend, timedelta(hours=1))
    await _answer(graph, config, "yes please")
    model_calls = model.calls

    model._responses.append(AIMessage(content="Sure, one moment."))
    result = await graph.ainvoke({"messages": [HumanMessage(content="yes, hold it again")]}, config)

    assert model.calls == model_calls + 1  # the next turn reaches the brain
    assert "__interrupt__" not in result
    assert str(result["messages"][-1].content) == "Sure, one moment."


async def test_a_yes_while_the_hold_is_alive_still_sends_the_approval_request() -> None:
    backend = ReportBackend(_due(20.0, 40.0))
    _hold_id, config, model, graph = await _held(backend, "u1:x274:alive", "text")
    model_calls = model.calls
    _after(backend, timedelta(seconds=10))

    result = await _answer(graph, config, "yes please")

    assert "__interrupt__" in result  # the request is out and the hold stays open
    assert backend.count("release_hold") == 0 and backend.count("confirm_hold") == 0
    assert model.calls == model_calls
