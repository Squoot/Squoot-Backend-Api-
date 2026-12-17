"""#274: a payment report is read whenever it arrives, and a yes is judged by when it arrived.

LangGraph replays ``confirm`` on every resume, re-consuming every earlier answer. The check that a
yes to a prepaid booking came after the hold ran out was clock-dependent, so a replay run after the
expiry read the FIRST yes (made in time) as lapsed, and a paid report that arrived late was never
read: the caller heard "nothing was booked", the hold was released and a paid appointment was lost.
The API now stamps each answer with its receipt time, which rides the checkpoint, so the decision is
the same on every replay, on any task and after a restart. These drive the real graph over the stub
backend with the clock moved between resumes, answering as the API does (stamped on arrival), and
once through the real API with a fresh graph over the same checkpoints.
"""

from __future__ import annotations

from datetime import timedelta

from concierge.brain.graph import backend_now, build_graph, stamp_receipt
from concierge.tools.backend import BookingStatus
from concierge.tools.prepaid import booked_sentence, hold_lapsed_sentence
from tests.unit.test_confirm_outcomes import NOW
from tests.unit.test_confirm_outcomes import _answer as _resume
from tests.unit.test_payment_report import ReportBackend, _held, _report
from tests.unit.test_prepaid_gate import _due


async def _answer(graph, config, answer, backend):
    """Resume as the API does: the answer stamped with the instant it arrived."""
    return await _resume(graph, config, stamp_receipt(answer, backend_now(backend)))


async def test_a_paid_report_after_the_expiry_is_read_after_a_yes_made_in_time() -> None:
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, model, graph = await _held(backend, "u1:expiry:paid-late", "text")
    backend._fixed_now = NOW + timedelta(seconds=10)
    assert "__interrupt__" in await _answer(
        graph, config, "yes please", backend
    )  # the approval request
    appointment = backend.plant(BookingStatus.CONFIRMED)
    backend._fixed_now = NOW + timedelta(hours=1)  # the payment finished after expires_at

    said = await _answer(graph, config, _report(hold_id, "paid", None, appointment), backend)

    assert str(said["messages"][-1].content) == booked_sentence()
    assert "appointment_status" in backend.calls, "the paid report was never read"


async def test_a_paid_report_after_the_expiry_is_read_after_two_yeses_made_in_time() -> None:
    """Each yes is decided once, so a second yes does not make the first one lapse either."""
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, model, graph = await _held(backend, "u1:expiry:two-yeses", "text")
    backend._fixed_now = NOW + timedelta(seconds=10)
    await _answer(graph, config, "yes please", backend)
    backend._fixed_now = NOW + timedelta(seconds=20)
    assert "__interrupt__" in await _answer(graph, config, "yes", backend)
    appointment = backend.plant(BookingStatus.CONFIRMED)
    backend._fixed_now = NOW + timedelta(hours=1)

    said = await _answer(graph, config, _report(hold_id, "paid", None, appointment), backend)

    assert str(said["messages"][-1].content) == booked_sentence()


async def test_a_paid_report_before_the_expiry_is_read() -> None:
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, model, graph = await _held(backend, "u1:expiry:paid-ok", "text")
    backend._fixed_now = NOW + timedelta(seconds=10)
    await _answer(graph, config, "yes please", backend)
    appointment = backend.plant(BookingStatus.CONFIRMED)
    backend._fixed_now = NOW + timedelta(seconds=30)

    said = await _answer(graph, config, _report(hold_id, "paid", None, appointment), backend)

    assert str(said["messages"][-1].content) == booked_sentence()


async def test_a_yes_that_comes_after_the_expiry_is_still_lapsed() -> None:
    """The memo decides each yes once; it does not turn the check off."""
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, model, graph = await _held(backend, "u1:expiry:late-yes", "text")
    backend._fixed_now = NOW + timedelta(hours=1)

    said = await _answer(graph, config, "yes please", backend)

    assert "__interrupt__" not in said
    assert str(said["messages"][-1].content) == hold_lapsed_sentence()
    assert "appointment_status" not in backend.calls


async def test_a_paid_report_after_the_expiry_is_read_after_a_restart() -> None:
    """The decision is not held in the process: a fresh graph over the same checkpoints (another
    task, or the same one restarted) reads the late report as the first did."""
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, model, graph = await _held(backend, "u1:expiry:restart", "text")
    backend._fixed_now = NOW + timedelta(seconds=10)
    assert "__interrupt__" in await _answer(graph, config, "yes please", backend)
    appointment = backend.plant(BookingStatus.CONFIRMED)
    backend._fixed_now = NOW + timedelta(hours=1)
    fresh = build_graph(
        backend, checkpointer=graph.checkpointer, model_factory=lambda tier, tools: model
    )

    said = await _answer(fresh, config, _report(hold_id, "paid", None, appointment), backend)

    assert str(said["messages"][-1].content) == booked_sentence()
    assert backend.calls.count("appointment_status") == 1


async def test_a_yes_stamped_late_is_lapsed_whatever_the_clock_says_now() -> None:
    """The stamp, not the clock at the replay, decides: a yes that arrived after the expiry is
    lapsed even when the clock the node reads has since gone back (and one in time is not)."""
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, model, graph = await _held(backend, "u1:expiry:stamp-rules", "text")
    late = stamp_receipt("yes please", NOW + timedelta(hours=1))

    said = await _resume(graph, config, late)  # the stub's clock still reads NOW

    assert str(said["messages"][-1].content) == hold_lapsed_sentence()


async def test_an_answer_with_no_stamp_is_read_against_the_clock_as_before() -> None:
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, model, graph = await _held(backend, "u1:expiry:no-stamp", "text")
    backend._fixed_now = NOW + timedelta(hours=1)

    said = await _resume(graph, config, "yes please")

    assert str(said["messages"][-1].content) == hold_lapsed_sentence()


def test_through_the_api_a_late_paid_report_is_read_by_a_fresh_app_over_the_same_checkpoints() -> (
    None
):
    """The real app stamps the yes it resumes with, so a second app and graph over the same
    checkpoints (another task, or a restart) read the late report and say booked."""
    from fastapi.testclient import TestClient

    from concierge.api import create_app
    from tests.unit.test_payment_report_api import _Brain, report, words

    brain = _Brain()
    hold = brain.gate()
    brain.backend._fixed_now = NOW + timedelta(seconds=10)
    brain.post({"message": "yes please"})
    assert brain.armed(), "the yes is answered with the approval request and the gate stays open"
    appointment = brain.backend.plant(BookingStatus.CONFIRMED)
    brain.backend._fixed_now = NOW + timedelta(hours=1)
    graph2 = build_graph(
        brain.backend,
        checkpointer=brain.graph.checkpointer,
        model_factory=lambda tier, tools: brain.model,
    )
    brain.client = TestClient(create_app(graph=graph2, backend=brain.backend))

    said = words(brain.post({"a2ui_action": report(hold, "paid", appointment_id=appointment)}))

    assert said == booked_sentence()
