"""The payment report ends a prepaid hold, and what the concierge says is the backend's read (#266).

Feature ``concierge-prepaid-checkout``, ai surface: TC-009, TC-010, TC-011, TC-012, TC-013, TC-041,
TC-058 and TC-059. FR-009..FR-013, INV-006, INV-004.

Two layers, both through the real graph (``build_graph`` with a scripted model):

* a spy over ``StubBackend`` that counts what the brain asked the backend for. Assertions are
  COUNTS: LangGraph replays ``confirm`` on resume, so a read or a release that sat inside the
  interrupt loop would show as two, and an absence proven only by the final state may simply never
  have been reached;
* the real ``HttpBackend`` over ``httpx.MockTransport``, asserting the PATHS requested: one read of
  the caller's own appointment, one release of the hold, and nothing that confirms, books or pays.
"""

from __future__ import annotations

import re
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.tools import capabilities
from concierge.tools.backend import BackendError, StubBackend
from concierge.tools.backend_http import HOLDS_PATH, MY_APPOINTMENTS_PATH
from concierge.tools.contracts import BookingStatus, Prepayment, PrepaymentStatus
from concierge.tools.prepaid import (
    PAYMENT_OUTCOME_MARK,
    PAYMENT_REASONS,
    PaymentReport,
    booked_sentence,
    keeps_hold_open,
    not_paid_retry_sentence,
    not_paid_sentence,
    paid_sentence,
    payment_pending_sentence,
    payment_report_of,
)
from concierge.tools.principal import Principal

from ._caller_picked import caller_picked
from .test_confirm_outcomes import SLOT, USER, _answer, _hold_call
from .test_go_contract_fixtures import ALICE, make_backend
from .test_prepaid_gate import (
    QUOTE_ANSWER_DUE,
    PrepaidServer,
    QuotingBackend,
    _answers,
    _due,
    _gate,
    _pending,
    _start,
)

OTHER = Principal(user_id="someone-else")


class ReportBackend(QuotingBackend):
    """A spy that also counts the appointment read, and can fail it."""

    def __init__(self, *quotes: Prepayment | BaseException, read_raises: Exception | None = None):
        super().__init__(*quotes)
        self.read_raises = read_raises

    async def appointment_status(self, principal: Principal, appointment_id: str) -> Any:
        self.calls.append("appointment_status")
        if self.read_raises is not None:
            raise self.read_raises
        return await super().appointment_status(principal, appointment_id)

    def plant(self, status: BookingStatus, *, owner: str = "caller") -> str:
        """A booking in the stub's world, returning its appointment id."""
        booking = StubBackend.seed_booking(
            self,
            owner="other" if owner == "other" else "caller",
            business_id="biz_salon_1",
            location_id="loc_bne_valley",
            service="Men's Haircut",
            start_at=SLOT,
            status=status,
            user_id=OTHER.user_id if owner == "other" else None,
        )
        assert booking.appointment_id
        return booking.appointment_id


def _report(hold_id: str, outcome: str, reason: str | None = None, appointment: str | None = None):
    return PaymentReport(
        hold_id=hold_id, outcome=outcome, reason=reason, appointment_id=appointment
    ).resume_value()


def _last_reply(result: dict) -> AIMessage:
    reply = result["messages"][-1]
    assert isinstance(reply, AIMessage), reply
    assert reply.additional_kwargs.get(PAYMENT_OUTCOME_MARK) is True
    return reply


def claims_booking(text: str) -> bool:
    """Whether ``text`` says a booking is made. The two things it may say without that: that
    nothing was booked, and that the payment is being confirmed."""
    cleaned = text.lower().replace("nothing was booked", "").replace("is being confirmed", "")
    return bool(re.search(r"booked|confirmed|you're in|all set", cleaned))


async def _held(backend: ReportBackend, thread: str, modality: str = "text"):
    result, config, model, graph = await _start(backend, thread, modality)
    hold_id = _gate(result)["hold_id"]
    return hold_id, config, model, graph


# --- the sentences are fixed, and only Confirmed says booked (TC-041, INV-006) -----------------------


def test_only_the_confirmed_read_says_booked() -> None:
    assert claims_booking(booked_sentence())
    assert not claims_booking(payment_pending_sentence())
    assert "being confirmed" in payment_pending_sentence()
    assert "appointments" in payment_pending_sentence()
    for reason in (*PAYMENT_REASONS, None):
        sentence = not_paid_sentence(reason)
        assert not claims_booking(sentence), sentence
        assert "did not go through" in sentence and "nothing was booked" in sentence
    for status in BookingStatus:
        said = paid_sentence(status)
        assert claims_booking(said) == (status is BookingStatus.CONFIRMED), (status, said)
    assert paid_sentence(None) == not_paid_sentence(None)  # not found, another client's, unreadable
    assert paid_sentence(BookingStatus.PAYMENT_PENDING) == payment_pending_sentence()
    assert paid_sentence(BookingStatus.CONFIRMED) == booked_sentence()


def test_a_sentence_names_the_reason_and_never_a_payment_detail() -> None:
    assert "declined" in not_paid_sentence("declined")
    assert "cancelled" in not_paid_sentence("cancelled")
    assert "ran out" in not_paid_sentence("window_lapsed")
    assert "taken" in not_paid_sentence("slot_unavailable")
    for reason in (*PAYMENT_REASONS, None):
        sentence = not_paid_sentence(reason)
        assert not any(ch.isdigit() for ch in sentence)
        assert "card number" not in sentence.lower() and "pin" not in sentence.lower().split()


# --- the report, as a resume value --------------------------------------------------------------------


def test_a_report_resume_value_carries_only_the_four_fields() -> None:
    value = PaymentReport("h1", "paid", None, "appt-1").resume_value()
    assert value == {
        "payment_report": {"hold_id": "h1", "outcome": "paid", "appointment_id": "appt-1"}
    }
    value = PaymentReport("h1", "not_paid", "declined").resume_value()
    assert value == {
        "payment_report": {"hold_id": "h1", "outcome": "not_paid", "reason": "declined"}
    }
    assert payment_report_of(value) == PaymentReport("h1", "not_paid", "declined")


@pytest.mark.parametrize(
    "answer",
    [
        None,
        "yes",
        {"confirmed": True},
        {"payment_report": "paid"},
        {"payment_report": {"hold_id": "h1", "outcome": "maybe"}},
        {"payment_report": {"hold_id": "", "outcome": "paid"}},
        {"payment_report": {"hold_id": "h1", "outcome": "not_paid", "reason": "angry"}},
        {"payment_report": {"hold_id": "h1", "outcome": "paid", "appointment_id": 7}},
    ],
)
def test_anything_that_is_not_a_valid_report_is_not_read_as_one(answer: Any) -> None:
    assert payment_report_of(answer) is None


# --- TC-009: Confirmed, after exactly one read ------------------------------------------------------------


async def test_tc009_a_paid_report_that_reads_confirmed_says_booked_after_one_read() -> None:
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, model, graph = await _held(backend, "u1:r009", "text")
    appointment = backend.plant(BookingStatus.CONFIRMED)
    calls_before, model_calls = list(backend.calls), model.calls

    result = await _answer(graph, config, _report(hold_id, "paid", None, appointment))

    assert _last_reply(result).content == booked_sentence()
    assert backend.calls[len(calls_before) :] == ["appointment_status", "release_hold"]
    assert backend.count("confirm_hold") == 0
    assert backend.count("create_hold") == 1
    assert backend.count("prepayment_quote") == 1
    assert model.calls == model_calls  # a fixed sentence: no model call
    assert "__interrupt__" not in result
    state = await graph.aget_state(config)
    assert state.values["pending_confirmation"] is None and not state.next
    assert len(_answers(result)) == 1  # the held call is answered exactly once
    assert appointment not in str(_last_reply(result).content)


async def test_tc009_the_same_over_a_spoken_call() -> None:
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, _model, graph = await _held(backend, "u1:r009v", "voice")
    appointment = backend.plant(BookingStatus.CONFIRMED)

    result = await _answer(graph, config, _report(hold_id, "paid", None, appointment))

    assert _last_reply(result).content == booked_sentence()
    assert backend.count("appointment_status") == 1 and backend.count("release_hold") == 1


# --- TC-010 / TC-058: payment pending ------------------------------------------------------------------


async def test_tc010_tc058_a_paid_report_that_reads_payment_pending_does_not_say_booked() -> None:
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, _model, graph = await _held(backend, "u1:r010", "text")
    appointment = backend.plant(BookingStatus.PAYMENT_PENDING)

    result = await _answer(graph, config, _report(hold_id, "paid", None, appointment))

    said = str(_last_reply(result).content)
    assert said == payment_pending_sentence()
    assert not claims_booking(said)
    assert backend.count("appointment_status") == 1 and backend.count("release_hold") == 1
    assert backend.count("confirm_hold") == 0


# --- TC-011 / TC-059: not paid ----------------------------------------------------------------------


_ENDS_THE_HOLD = ("window_lapsed", "slot_unavailable")
_KEEPS_THE_HOLD = [r for r in [*PAYMENT_REASONS, None] if r not in _ENDS_THE_HOLD]


@pytest.mark.parametrize("reason", _ENDS_THE_HOLD)
async def test_tc011_a_not_paid_report_that_ends_the_hold_says_nothing_was_booked_and_releases(
    reason: str,
) -> None:
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, model, graph = await _held(backend, f"u1:r011:{reason}", "text")
    model_calls = model.calls

    result = await _answer(graph, config, _report(hold_id, "not_paid", reason))

    said = str(_last_reply(result).content)
    assert said == not_paid_sentence(reason)
    assert not claims_booking(said) and "nothing was booked" in said
    assert backend.count("appointment_status") == 0  # nothing was paid, so nothing to read
    assert backend.count("release_hold") == 1
    assert backend.count("confirm_hold") == 0 and backend.count("create_hold") == 1
    assert model.calls == model_calls
    assert len(_answers(result)) == 1


# --- TC-044 / EC-005: a bank decline leaves the hold approvable -------------------------------------


@pytest.mark.parametrize("reason", _KEEPS_THE_HOLD)
async def test_tc044_a_not_paid_report_says_nothing_was_booked_and_the_hold_can_be_approved_again(
    reason: str | None,
) -> None:
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, model, graph = await _held(backend, f"u1:r044:{reason}", "text")
    model_calls = model.calls
    assert keeps_hold_open(PaymentReport(hold_id=hold_id, outcome="not_paid", reason=reason))

    result = await _answer(graph, config, _report(hold_id, "not_paid", reason))

    # The same interrupt stays live, with the hold open: said, nothing booked, nothing released.
    assert "__interrupt__" in result
    said = _gate(result)["assistant_reply"]
    assert said == not_paid_retry_sentence(reason)
    assert not claims_booking(said) and "nothing was booked" in said
    assert _gate(result)["hold_id"] == hold_id
    assert "approval_request" not in _gate(result)  # told, not re-sent: the app's card asks again
    assert backend.count("release_hold") == 0
    assert backend.count("confirm_hold") == 0 and backend.count("appointment_status") == 0
    assert model.calls == model_calls
    assert not _answers(result)  # the held call is still unanswered: confirm answers it once

    # And the caller can approve it again: a yes sends the approval request for the same hold.
    again = await _answer(graph, config, "yes")
    assert "__interrupt__" in again
    assert _gate(again)["approval_request"]["hold_id"] == hold_id
    assert backend.count("confirm_hold") == 0 and backend.count("release_hold") == 0

    # A second report after that one, then a paid one, still ends it once.
    appointment = backend.plant(BookingStatus.CONFIRMED)
    final = await _answer(graph, config, _report(hold_id, "paid", None, appointment))
    assert str(_last_reply(final).content) == booked_sentence()
    assert backend.count("release_hold") == 1
    assert backend.count("appointment_status") == 1
    assert len(_answers(final)) == 1


async def test_tc011_a_not_paid_report_ignores_an_appointment_id_it_carries() -> None:
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, _model, graph = await _held(backend, "u1:r011:id", "text")
    appointment = backend.plant(BookingStatus.CONFIRMED)

    result = await _answer(graph, config, _report(hold_id, "not_paid", "declined", appointment))

    assert not claims_booking(_gate(result)["assistant_reply"])
    assert backend.count("appointment_status") == 0


@pytest.mark.parametrize(
    "case",
    [
        "cancelled",
        "not_found",
        "other_client",
        "read_error",
        "no_id",
        "completed",
        "pending_status",
    ],
)
async def test_tc011_tc059_a_paid_report_whose_booking_is_not_confirmed_is_not_paid(
    case: str,
) -> None:
    backend = ReportBackend(
        _due(20.0, 40.0),
        read_raises=BackendError("secret detail") if case == "read_error" else None,
    )
    hold_id, config, _model, graph = await _held(backend, f"u1:r059:{case}", "text")
    appointment: str | None = {
        "cancelled": lambda: backend.plant(BookingStatus.CANCELLED),
        "not_found": lambda: "appt-that-does-not-exist",
        "other_client": lambda: backend.plant(BookingStatus.CONFIRMED, owner="other"),
        "read_error": lambda: "appt-1",
        "no_id": lambda: None,
        "completed": lambda: backend.plant(BookingStatus.COMPLETED),
        "pending_status": lambda: backend.plant(BookingStatus.PENDING),
    }[case]()

    result = await _answer(graph, config, _report(hold_id, "paid", None, appointment))

    said = str(_last_reply(result).content)
    assert said == not_paid_sentence(None)
    assert not claims_booking(said)
    assert "secret detail" not in said
    assert backend.count("appointment_status") == (0 if case == "no_id" else 1)
    assert backend.count("release_hold") == 1
    assert backend.count("confirm_hold") == 0
    assert len(_answers(result)) == 1


# --- TC-012: one release, however the node replays -------------------------------------------------------


@pytest.mark.parametrize("outcome", ["paid", "not_paid"])
async def test_tc012_the_hold_is_released_once_after_any_report_even_after_replays(
    outcome: str,
) -> None:
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, model, graph = await _held(backend, f"u1:r012:{outcome}", "text")
    appointment = backend.plant(BookingStatus.CONFIRMED)
    calls_at_gate = model.calls

    # The node replays every earlier answer on each resume: a yes and an unclear one come first.
    assert "__interrupt__" in await _answer(graph, config, "yes")
    assert "__interrupt__" in await _answer(graph, config, "hmm")
    assert backend.count("release_hold") == 0 and backend.count("appointment_status") == 0
    reason = "window_lapsed" if outcome == "not_paid" else "declined"
    result = await _answer(graph, config, _report(hold_id, outcome, reason, appointment))

    assert backend.count("release_hold") == 1
    assert backend.count("appointment_status") == (1 if outcome == "paid" else 0)
    assert model.calls == calls_at_gate + 1  # only the one unclear answer, once
    assert len(_answers(result)) == 1
    assert (await graph.aget_state(config)).values["pending_confirmation"] is None


# --- TC-013 / FR-013: nothing re-holds on its own --------------------------------------------------------


async def test_tc013_after_a_not_paid_report_no_hold_until_the_caller_asks_again() -> None:
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, model, graph = await _held(backend, "u1:r013", "text")
    model_calls = model.calls

    result = await _answer(graph, config, _report(hold_id, "not_paid", "slot_unavailable"))

    assert "__interrupt__" not in result
    assert model.calls == model_calls  # no model call that could propose a hold
    assert backend.count("create_hold") == 1
    # The caller asks again: the model now proposes a hold, and only now is one created.
    provider = "biz_salon_1"
    model._responses.append(
        AIMessage(content="", tool_calls=[_hold_call(provider, "loc_bne_valley")])
    )
    again = await graph.ainvoke(
        {"messages": [("user", "try another time")], "pending_confirmation": None}, config=config
    )
    assert backend.count("create_hold") == 2
    assert "__interrupt__" in again and _gate(again)["hold_id"] != hold_id


# --- a report that does not match the gate is no answer at all ---------------------------------------


async def test_a_report_for_another_hold_leaves_the_gate_open_and_does_nothing() -> None:
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, model, graph = await _held(backend, "u1:rstray", "text")
    model_calls = model.calls

    result = await _answer(graph, config, _report("hold-of-another-card", "paid", None, "appt-1"))

    assert "__interrupt__" in result and _gate(result)["hold_id"] == hold_id
    assert backend.count("appointment_status") == 0 and backend.count("release_hold") == 0
    assert backend.count("confirm_hold") == 0
    assert model.calls == model_calls
    assert not _answers(result)
    assert (await _pending(graph, config))["hold_id"] == hold_id


async def test_a_report_for_a_hold_not_known_to_be_prepaid_is_no_answer() -> None:
    backend = ReportBackend(Prepayment(status=PrepaymentStatus.NONE))
    hold_id, config, model, graph = await _held(backend, "u1:rnone", "text")
    model_calls = model.calls

    result = await _answer(graph, config, _report(hold_id, "paid", None, "appt-1"))

    assert "__interrupt__" in result
    assert backend.count("appointment_status") == 0 and backend.count("release_hold") == 0
    assert model.calls == model_calls
    # The gate is still the ordinary one: a yes books, as it always did.
    booked = await _answer(graph, config, {"confirmed": True})
    assert backend.count("confirm_hold") == 1
    assert "__interrupt__" not in booked


# --- the backend seam -----------------------------------------------------------------------------------


async def test_the_stub_reads_only_the_callers_own_appointment() -> None:
    backend = ReportBackend()
    mine = backend.plant(BookingStatus.CONFIRMED)
    pending = backend.plant(BookingStatus.PAYMENT_PENDING)
    theirs = backend.plant(BookingStatus.CONFIRMED, owner="other")

    assert await StubBackend.appointment_status(backend, USER, mine) is BookingStatus.CONFIRMED
    assert (
        await StubBackend.appointment_status(backend, USER, pending)
        is BookingStatus.PAYMENT_PENDING
    )
    assert await StubBackend.appointment_status(backend, USER, theirs) is None
    assert await StubBackend.appointment_status(backend, USER, "nope") is None


async def test_the_capability_reads_unreadable_as_not_found_and_logs_no_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    backend = ReportBackend(read_raises=BackendError("secret text for Alice"))
    with caplog.at_level("WARNING"):
        said = await capabilities.appointment_status(USER, backend, "appt-1")
    assert said is None
    assert "BackendError" in caplog.text
    assert "secret text" not in caplog.text and "appt-1" not in caplog.text


APPOINTMENT = "2471c75b-3dc9-438d-81ec-691f15071efc"
APPOINTMENT_PATH = f"{MY_APPOINTMENTS_PATH}/{APPOINTMENT}"


class AppointmentServer(PrepaidServer):
    """Go, with the one-appointment read: ``answer`` is a status code or the body to return."""

    def __init__(self, answer: int | dict[str, Any]) -> None:
        super().__init__(QUOTE_ANSWER_DUE)
        self.answer = answer

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.startswith(MY_APPOINTMENTS_PATH + "/"):
            self.requests.append(request)
            if isinstance(self.answer, int):
                return httpx.Response(self.answer, json={"error": "x", "code": "booking_not_found"})
            return httpx.Response(200, json=self.answer)
        return super().__call__(request)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ({"id": APPOINTMENT, "booking_ref": "SQ1", "status": 2}, BookingStatus.CONFIRMED),
        ({"id": APPOINTMENT, "booking_ref": "SQ1", "status": 9}, BookingStatus.PAYMENT_PENDING),
        ({"id": APPOINTMENT, "booking_ref": "SQ1", "status": 5}, BookingStatus.CANCELLED),
        ({"id": APPOINTMENT, "booking_ref": "SQ1", "status": 99}, BookingStatus.UNKNOWN),
        ({"id": APPOINTMENT, "booking_ref": "SQ1"}, BookingStatus.UNKNOWN),
        (404, None),
    ],
)
async def test_the_http_read_asks_the_callers_own_appointment_and_says_its_status(
    answer: int | dict[str, Any], expected: BookingStatus | None
) -> None:
    server = AppointmentServer(answer)
    backend = make_backend(server)

    assert await backend.appointment_status(ALICE, APPOINTMENT) is expected

    assert server.paths == [f"GET {APPOINTMENT_PATH}"]
    assert server.requests[0].headers["authorization"].startswith("Bearer ")


async def test_the_http_read_that_cannot_be_read_raises() -> None:
    server = AppointmentServer(500)
    backend = make_backend(server)

    with pytest.raises(BackendError):
        await backend.appointment_status(ALICE, APPOINTMENT)

    assert server.paths == [f"GET {APPOINTMENT_PATH}"]


async def test_the_http_read_with_no_sign_in_asks_nothing() -> None:
    server = AppointmentServer({"status": 2})
    backend = make_backend(server)

    with pytest.raises(BackendError):
        await backend.appointment_status(Principal(user_id="usr_alice"), APPOINTMENT)

    assert server.paths == []


async def test_the_http_read_quotes_an_id_so_it_cannot_leave_its_path() -> None:
    server = AppointmentServer(404)
    backend = make_backend(server)

    assert await backend.appointment_status(ALICE, "../me/profile") is None

    assert [r.url.raw_path.decode() for r in server.requests] == [
        f"{MY_APPOINTMENTS_PATH}/..%2Fme%2Fprofile"
    ]


# --- over the real client: one read, one release, nothing that pays ----------------------------------------


async def _start_http(server: PrepaidServer, thread: str):
    from concierge.config import LOCATION_CONFIG_KEY
    from concierge.tools.handles import conversation_id_of, get_handle_store
    from concierge.tools.principal import PRINCIPAL_CONFIG_KEY

    from .test_go_contract_fixtures import BLOOM, CREATE_CALL, VALLEY
    from .test_go_contract_fixtures import ScriptedModel as GoScriptedModel

    backend = make_backend(server)
    config = {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: ALICE,
            "thread_id": thread,
            LOCATION_CONFIG_KEY: (-27.4698, 153.0251),
        }
    }
    handles = await get_handle_store().substitute(
        conversation_id_of(config), {"business_id": BLOOM, "location_id": VALLEY}
    )
    args = {
        k: handles.get(k, v) if k in ("business_id", "location_id") else v
        for k, v in CREATE_CALL["args"].items()
    }
    hold = {**CREATE_CALL, "args": args}
    model = GoScriptedModel([AIMessage(content="", tool_calls=[hold]), AIMessage(content="ok")])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    first = await graph.ainvoke(
        {"messages": caller_picked(hold), "pending_confirmation": None}, config=config
    )
    assert "__interrupt__" in first
    return graph, config, dict(first["__interrupt__"][0].value)["hold_id"], model


def _nothing_confirms_or_pays(server: PrepaidServer) -> None:
    for request in server.requests:
        path = request.url.path.rstrip("/")
        assert not path.endswith("/confirm"), server.paths
        assert path != MY_APPOINTMENTS_PATH or request.method == "GET", server.paths
        assert not path.endswith("/payment"), server.paths
        assert "/pay" not in path and "/checkout" not in path and "/stripe" not in path, (
            server.paths
        )


@pytest.mark.parametrize(
    ("answer", "outcome", "claims"),
    [
        ({"id": APPOINTMENT, "booking_ref": "SQ1", "status": 2}, "paid", True),
        ({"id": APPOINTMENT, "booking_ref": "SQ1", "status": 9}, "paid", False),
        ({"id": APPOINTMENT, "booking_ref": "SQ1", "status": 5}, "paid", False),
        (404, "paid", False),
        (500, "paid", False),
        (404, "not_paid", False),
    ],
    ids=["confirmed", "pending", "cancelled", "not-found", "read-failed", "not-paid"],
)
async def test_over_the_real_client_a_report_reads_once_releases_once_and_pays_nothing(
    answer: int | dict[str, Any], outcome: str, claims: bool
) -> None:
    server = AppointmentServer(answer)
    graph, config, hold_id, model = await _start_http(server, f"u1:http:{outcome}:{answer}")
    before = len(server.requests)
    unused = len(model._responses)

    reason = "window_lapsed" if outcome == "not_paid" else "declined"
    result = await _answer(graph, config, _report(hold_id, outcome, reason, APPOINTMENT))

    made = server.paths[before:]
    reads = [p for p in made if p == f"GET {APPOINTMENT_PATH}"]
    releases = [p for p in made if p.startswith("DELETE ")]
    assert len(reads) == (1 if outcome == "paid" else 0), made
    assert len(releases) == 1 and releases[0].startswith(f"DELETE {HOLDS_PATH}/"), made
    assert len(made) == len(reads) + len(releases), made  # and nothing else
    assert claims_booking(str(_last_reply(result).content)) is claims
    assert len(model._responses) == unused  # the scripted model was never asked again
    _nothing_confirms_or_pays(server)
