"""A payment report over ``/v1/chat`` (#266, feature ``concierge-prepaid-checkout``, ai surface).

The real app, the real graph and gate, a streaming scripted model and a spy backend, so what is
asserted is what the app is sent back: TC-009 / TC-010 / TC-011 (the words), TC-012 / TC-013 (one
release, no model after a not-paid), TC-041 (only a Confirmed read says booked, on every reply
path), TC-043 / INV-008 (nothing but the four fields is kept anywhere), and a report that matches no
open prepaid card (EC-013 / A8: nothing resumed, nothing booked).
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from pipecat.frames.frames import EndFrame

import concierge.api as api_module
import concierge.observability.conversation_log as conversation_log_module
from concierge.agent_ui.actions import (
    action_words,
    is_payment_report_action,
    payment_report_for,
    read_renderer_message,
    reduced_payment_report,
)
from concierge.api import create_app
from concierge.brain.graph import build_graph
from concierge.memory import thread_id
from concierge.tools.contracts import BookingStatus
from concierge.tools.prepaid import (
    booked_sentence,
    known_prepaid,
    not_paid_retry_sentence,
    not_paid_sentence,
    payment_pending_sentence,
    stale_report_sentence,
)

from ._a2ui import CAPS, book
from ._caller_picked import caller_picked
from ._helpers import RecordingConversationLog
from .test_agent_ui_cards import _events
from .test_conversation_log_agents import StreamingScriptedModel
from .test_payment_report import ReportBackend, claims_booking
from .test_prepaid_gate import NONE, _due
from .test_transport_confirm_card import _app_sends, _assemble, _says, _the_card
from .test_transport_gate_answer_replays import _question_heard
from .test_transport_pipeline import _GATE_HOLD_CALL, _run, _wait_for

JUNK = {
    "card_number": "4242424242424242",
    "client_secret": "pi_3Abc_secret_zzz",
    "pin": "482913",
    "payment_method": "pm_card_visa",
}
HOLD_CALL = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "staff_name": "Marcus",
        "start_at": "2026-07-20T15:00:00+00:00",
        "location_id": "loc_bne_valley",
    },
    "id": "call_hold_1",
    "type": "tool_call",
}


def report(
    hold_id: str,
    outcome: str,
    reason: str | None = None,
    appointment_id: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """The payment report the app sends, with whatever else a client puts in the context."""
    context: dict[str, Any] = {"hold_id": hold_id, "outcome": outcome}
    if reason is not None:
        context["reason"] = reason
    if appointment_id is not None:
        context["appointment_id"] = appointment_id
    context.update(extra)
    return {
        "version": "1.0",
        "action": {
            "name": "payment_report",
            "surfaceId": f"confirm-{hold_id}",
            "sourceComponentId": "root",
            "timestamp": "2026-11-22T10:00:00Z",
            "context": context,
        },
    }


class _TraceCapture(BaseCallbackHandler):
    """Everything the tracing callbacks are handed, as text."""

    raise_error = False

    def __init__(self) -> None:
        self.seen: list[str] = []

    def _keep(self, *args: Any, **kwargs: Any) -> None:
        self.seen.append(repr(args) + repr(kwargs))

    on_chain_start = on_chain_end = on_tool_start = on_tool_end = _keep  # type: ignore[assignment]
    on_chat_model_start = on_llm_start = on_llm_end = on_custom_event = _keep  # type: ignore[assignment]


class _Brain:
    def __init__(self, extra_replies: list[AIMessage] | None = None) -> None:
        self.backend = ReportBackend(_due(110, 110))
        self.model = StreamingScriptedModel(
            replies=[AIMessage(content="", tool_calls=[HOLD_CALL]), *(extra_replies or [])]
        )
        self.graph = build_graph(
            self.backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: self.model
        )
        self.client = TestClient(create_app(graph=self.graph, backend=self.backend))
        self.session = "s-report"

    def post(self, body: dict[str, Any], **headers: str) -> list[tuple[str, Any]]:
        return _events(
            self.client,
            {"a2ui_capabilities": CAPS, "session_id": self.session, **body},
            **headers,
        )

    def gate(self) -> str:
        asked = self.post({"message": "book a Men's Haircut at 3pm"})
        confirm = next(data for name, data in asked if name == "confirm")
        assert known_prepaid(self.state().values["pending_confirmation"])
        return str(confirm["hold_id"])

    def state(self) -> Any:
        config = {"configurable": {"thread_id": thread_id("u1", self.session)}}
        return asyncio.run(self.graph.aget_state(config))

    def armed(self) -> bool:
        return bool(self.state().interrupts)


def words(events: list[tuple[str, Any]]) -> str:
    return "".join(str(d["text"]) for name, d in events if name == "token")


def kinds(events: list[tuple[str, Any]]) -> list[str]:
    return [name for name, _ in events]


# --- the words of every outcome (TC-009, TC-010, TC-011, TC-041) --------------------------------------


def test_tc009_a_paid_report_that_reads_confirmed_says_booked() -> None:
    brain = _Brain()
    hold = brain.gate()
    appointment = brain.backend.plant(BookingStatus.CONFIRMED)
    before = brain.backend.calls.count("appointment_status")

    events = brain.post({"a2ui_action": report(hold, "paid", appointment_id=appointment)})

    assert words(events) == booked_sentence()
    assert kinds(events)[-1] == "done" and "error" not in kinds(events)
    assert brain.backend.calls.count("appointment_status") - before == 1
    assert brain.backend.calls.count("release_hold") == 1
    assert brain.backend.calls.count("confirm_hold") == 0
    assert not brain.armed()


def test_tc010_a_paid_report_that_reads_payment_pending_does_not_say_booked() -> None:
    brain = _Brain()
    hold = brain.gate()
    appointment = brain.backend.plant(BookingStatus.PAYMENT_PENDING)

    said = words(brain.post({"a2ui_action": report(hold, "paid", appointment_id=appointment)}))

    assert said == payment_pending_sentence()
    assert not claims_booking(said)
    assert brain.backend.calls.count("release_hold") == 1


@pytest.mark.parametrize("reason", ["window_lapsed", "slot_unavailable"])
def test_tc011_a_not_paid_report_that_ends_the_hold_says_nothing_was_booked_and_never_asks_the_model(
    reason: str,
) -> None:
    brain = _Brain(extra_replies=[AIMessage(content="HOLD AGAIN?")])
    hold = brain.gate()
    asked = len(brain.model.replies)

    events = brain.post({"a2ui_action": report(hold, "not_paid", reason)})

    assert words(events) == not_paid_sentence(reason)
    assert not claims_booking(words(events))
    assert len(brain.model.replies) == asked  # FR-013: no model call after a not-paid report
    assert brain.backend.calls.count("release_hold") == 1
    assert brain.backend.calls.count("appointment_status") == 0
    assert brain.backend.calls.count("confirm_hold") == 0
    assert not brain.armed()


@pytest.mark.parametrize("reason", ["cancelled", "declined", "could_not_start", "unknown", None])
def test_tc044_a_declined_payment_says_nothing_was_booked_and_the_hold_stays_open(
    reason: str | None,
) -> None:
    brain = _Brain(extra_replies=[AIMessage(content="HOLD AGAIN?")])
    hold = brain.gate()
    asked = len(brain.model.replies)

    events = brain.post({"a2ui_action": report(hold, "not_paid", reason)})

    confirm = next(data for name, data in events if name == "confirm")
    assert confirm["assistant_reply"] == not_paid_retry_sentence(reason)
    assert not claims_booking(confirm["assistant_reply"])
    assert confirm["hold_id"] == hold
    assert "approval_request" not in confirm and "approval_open" not in confirm
    # No card goes out with it: the app's own card asks again, and the confirm card stays down.
    assert not [name for name, _ in events if name == "action"]
    assert len(brain.model.replies) == asked
    assert brain.backend.calls.count("release_hold") == 0
    assert brain.backend.calls.count("confirm_hold") == 0
    assert brain.armed()


@pytest.mark.parametrize(
    "status",
    [s for s in BookingStatus if s not in (BookingStatus.CONFIRMED, BookingStatus.PAYMENT_PENDING)],
)
def test_tc041_a_paid_report_says_booked_only_for_confirmed(status: BookingStatus) -> None:
    brain = _Brain()
    hold = brain.gate()
    appointment = brain.backend.plant(status)

    said = words(brain.post({"a2ui_action": report(hold, "paid", appointment_id=appointment)}))

    assert said == not_paid_sentence(None)
    assert not claims_booking(said)


def test_tc041_a_paid_report_for_a_missing_or_another_clients_booking_is_not_paid() -> None:
    for appointment in ("appt_nobody", None, "other"):
        brain = _Brain()
        hold = brain.gate()
        if appointment == "other":
            appointment = brain.backend.plant(BookingStatus.CONFIRMED, owner="other")
        said = words(brain.post({"a2ui_action": report(hold, "paid", appointment_id=appointment)}))
        assert said == not_paid_sentence(None), appointment
        assert brain.backend.calls.count("release_hold") == 1


def test_tc041_an_unreadable_booking_is_not_paid() -> None:
    brain = _Brain()
    brain.backend.read_raises = RuntimeError("boom")
    hold = brain.gate()
    appointment = brain.backend.plant(BookingStatus.CONFIRMED)

    said = words(brain.post({"a2ui_action": report(hold, "paid", appointment_id=appointment)}))

    assert said == not_paid_sentence(None)


def test_tc009_over_a_spoken_call_the_reply_is_the_same_words() -> None:
    brain = _Brain()
    hold = brain.gate()
    appointment = brain.backend.plant(BookingStatus.CONFIRMED)

    events = brain.post(
        {"a2ui_action": report(hold, "paid", appointment_id=appointment)},
        **{"X-Modality": "voice"},
    )

    assert words(events) == booked_sentence()
    assert kinds(events)[-1] == "done"


# --- a report that matches no open prepaid card (EC-013, A8) -------------------------------------------


def test_a_report_with_no_open_gate_resumes_nothing_and_books_nothing() -> None:
    brain = _Brain()
    appointment = brain.backend.plant(BookingStatus.CONFIRMED)

    events = brain.post({"a2ui_action": report("hold_gone", "paid", appointment_id=appointment)})

    assert words(events) == stale_report_sentence()
    assert not claims_booking(words(events))
    assert kinds(events)[-1] == "done"
    assert brain.backend.calls.count("appointment_status") == 0
    assert brain.backend.calls.count("release_hold") == 0
    assert brain.backend.calls.count("confirm_hold") == 0


def test_a_report_for_another_hold_leaves_the_open_gate_open() -> None:
    brain = _Brain()
    hold = brain.gate()

    events = brain.post({"a2ui_action": report("hold_other", "paid", appointment_id="appt_x")})

    assert words(events) == stale_report_sentence()
    assert brain.armed()
    assert brain.backend.calls.count("release_hold") == 0
    assert brain.backend.calls.count("appointment_status") == 0
    # and the gate still answers the caller's own yes/no afterwards
    assert brain.state().interrupts[0].value["hold_id"] == hold


@pytest.mark.parametrize(
    "bad",
    [
        {"outcome": "maybe"},
        {"outcome": "paid", "reason": "because"},
        {"hold_id": ""},
        {"outcome": None},
    ],
    ids=["bad-outcome", "bad-reason", "empty-hold", "no-outcome"],
)
def test_a_malformed_report_is_neither_resumed_nor_put_into_words(bad: dict[str, Any]) -> None:
    brain = _Brain()
    hold = brain.gate()
    body = report(hold, "paid", appointment_id="appt_x")
    body["action"]["context"].update(bad)

    events = brain.post({"a2ui_action": body})

    assert words(events) == stale_report_sentence()
    assert brain.armed()
    assert brain.backend.calls.count("release_hold") == 0


def test_a_report_from_the_wrong_card_is_not_a_report() -> None:
    brain = _Brain()
    hold = brain.gate()
    body = report(hold, "not_paid", "cancelled")
    body["action"]["sourceComponentId"] = "other"

    assert words(brain.post({"a2ui_action": body})) == stale_report_sentence()
    assert brain.armed()


def test_a_report_for_a_hold_not_known_to_be_prepaid_is_not_a_report() -> None:
    brain = _Brain()
    brain.backend.quotes = [NONE]  # nothing due: a hold the caller simply confirms
    hold = brain.post({"message": "book a Men's Haircut at 3pm"})
    confirm = next(data for name, data in hold if name == "confirm")

    said = words(brain.post({"a2ui_action": report(str(confirm["hold_id"]), "paid")}))

    assert said == stale_report_sentence()
    assert brain.armed()


def test_the_book_tap_still_answers_the_gate_after_a_stray_report() -> None:
    brain = _Brain()
    hold = brain.gate()
    brain.post({"a2ui_action": report("hold_other", "not_paid", "cancelled")})

    brain.post({"a2ui_action": book(hold, False)})

    assert not brain.armed()
    assert brain.backend.calls.count("release_hold") == 1


# --- nothing but the four fields is kept (TC-043, INV-008) -----------------------------------------------


def test_tc043_junk_keys_never_reach_the_log_the_recorder_or_the_traces(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    recording = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", recording)
    capture = _TraceCapture()
    monkeypatch.setattr(api_module, "callbacks", lambda: [capture])
    caplog.set_level(logging.DEBUG)
    brain = _Brain()
    hold = brain.gate()
    appointment = brain.backend.plant(BookingStatus.CONFIRMED)

    events = brain.post(
        {"a2ui_action": report(hold, "paid", None, appointment, **JUNK, userMessage="x")}
    )

    assert words(events) == booked_sentence()
    everything = "\n".join(
        [
            json.dumps(recording.records, default=str),
            caplog.text,
            "\n".join(capture.seen),
            json.dumps([r.getMessage() for r in caplog.records]),
            repr(brain.state().values),
            json.dumps(events, default=str),
        ]
    )
    for value in JUNK.values():
        assert value not in everything, value
    for key in JUNK:
        assert f'"{key}"' not in everything and f"'{key}'" not in everything, key
    # The reduced form is what was recorded of the tap.
    taps = [r for r in recording.records if "payment_report" in json.dumps(r, default=str)]
    assert taps, "the report tap was not recorded at all"
    recorded = json.dumps(recording.records, default=str)
    assert hold in recorded and appointment not in caplog.text


def test_tc043_junk_keys_on_an_unmatched_report_are_dropped_too(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    recording = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", recording)
    caplog.set_level(logging.DEBUG)
    brain = _Brain()

    brain.post({"a2ui_action": report("hold_gone", "not_paid", "declined", **JUNK)})

    everything = json.dumps(recording.records, default=str) + caplog.text
    for value in (*JUNK.values(), *(f'"{k}"' for k in JUNK), *(f"'{k}'" for k in JUNK)):
        assert value not in everything, value


def test_tc043_a_malformed_report_is_recorded_by_name_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", recording)
    brain = _Brain()
    hold = brain.gate()
    body = report(hold, "maybe", **JUNK)

    brain.post({"a2ui_action": body})

    everything = json.dumps(recording.records, default=str)
    for value in (*JUNK.values(), *(f'"{k}"' for k in JUNK), *(f"'{k}'" for k in JUNK)):
        assert value not in everything, value


# --- the classifier --------------------------------------------------------------------------------------


def _action(body: dict[str, Any]) -> Any:
    return read_renderer_message(body)


def test_the_classifier_keeps_four_fields_and_only_on_the_cards_own_surface() -> None:
    found = payment_report_for(_action(report("h1", "not_paid", "declined", "appt_1", **JUNK)))
    assert found is not None
    assert found.resume_value() == {
        "payment_report": {
            "hold_id": "h1",
            "outcome": "not_paid",
            "reason": "declined",
            "appointment_id": "appt_1",
        }
    }
    wrong_surface = report("h1", "paid")
    wrong_surface["action"]["surfaceId"] = "confirm-h2"
    assert payment_report_for(_action(wrong_surface)) is None
    assert payment_report_for(_action(book("h1"))) is None
    assert is_payment_report_action(_action(report("h1", "paid")))
    assert not is_payment_report_action(_action(book("h1")))


def test_a_report_is_never_put_into_words_and_is_recorded_reduced() -> None:
    action = _action(report("h1", "paid", None, "appt_1", **JUNK))
    spoken = action_words(action)
    reduced = json.dumps(reduced_payment_report(action))
    for value in (*JUNK.values(), *JUNK):
        assert value not in spoken
        assert value not in reduced
    assert "h1" in reduced
    bad = _action(report("h1", "maybe", **JUNK))
    assert reduced_payment_report(bad) == {"name": "payment_report"}


# --- over a call: the card's tap goes through the voice stage unchanged (no new path) -----------------------


async def test_tc009_a_payment_report_tapped_on_a_call_is_relayed_reduced_and_said(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import concierge.transport.confirm_card as confirm_card_module

    backend = ReportBackend(_due(110, 110))
    monkeypatch.setattr("tests.unit.test_transport_confirm_card.StubBackend", lambda now: backend)
    relayed: list[dict[str, Any]] = []
    real_resume = confirm_card_module.resume_gate

    async def _spy(**kwargs: Any) -> Any:
        relayed.append(kwargs["a2ui_action"])
        return await real_resume(**kwargs)

    monkeypatch.setattr(confirm_card_module, "resume_gate", _spy)
    recording = RecordingConversationLog()
    caplog.set_level(logging.DEBUG)
    call, brain, to_app = await _assemble(monkeypatch, recording)

    async def _drive() -> None:
        # The caller's words on this call ("Book me a haircut with Geoffrey.") name neither the
        # service nor the time, so they pick them as a caller does on a card: by tap.
        await call.app.state.graph.aupdate_state(
            {"configurable": {"thread_id": thread_id("u1", "s1")}},
            {"messages": caller_picked(_GATE_HOLD_CALL), "pending_confirmation": None},
        )
        await call.book()
        hold_id = await _the_card(to_app)
        await _question_heard(call, "r-said-0")
        appointment = backend.plant(BookingStatus.CONFIRMED)
        await _app_sends(
            call,
            "a2ui_action",
            report(hold_id, "paid", appointment_id=appointment, **JUNK),
            "tap-report",
        )
        await _wait_for(lambda: bool(_says(call.sent, booked_sentence())))
        await asyncio.sleep(0.1)
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert brain.turns == ["delegation", "tap"]
    [forwarded] = relayed
    assert set(forwarded["action"]["context"]) == {"hold_id", "outcome", "appointment_id"}
    everything = json.dumps(recording.records, default=str) + caplog.text + json.dumps(forwarded)
    for value in (*JUNK.values(), *(f'"{k}"' for k in JUNK)):
        assert value not in everything, value
    assert backend.calls.count("release_hold") == 1
    assert backend.calls.count("confirm_hold") == 0
