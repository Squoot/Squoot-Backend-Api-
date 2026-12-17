"""The create readback asks the backend what the booking will ask to be paid (#264).

Feature ``concierge-prepaid-checkout``, ai surface: TC-001, TC-002, TC-003, TC-004, TC-005, TC-042
(its ai part) and TC-044.

Two layers, both through the real assembly:

* the HTTP client, over ``httpx.MockTransport`` with the shapes copied from Go's ``openapi.yaml``
  (``POST /me/appointments/prepayment-quote``, ``PrepaymentQuote``, ``Hold``, ``HoldLine``);
* the real graph, a scripted model and a spy over ``StubBackend`` that counts what the brain asked
  the backend for. Assertions are COUNTS: LangGraph replays nodes on resume, and an absence proven
  only by final state may simply never have been reached.
"""

from __future__ import annotations

import re
from typing import Any

import httpx
import pytest
from langchain_core.messages import ToolMessage

from concierge.tools import _hold_content
from concierge.tools.backend import BackendError, StubBackend
from concierge.tools.backend_http import PREPAYMENT_QUOTE_PATH, HttpBackend, _parse_hold
from concierge.tools.contracts import HoldAction, Prepayment, PrepaymentStatus

from .test_backend_http_writes import (
    ALICE,
    BIZ,
    LOC,
    STAFF_MARCUS,
    SVC,
    Server,
    _go_hold,
    _line,
    make_backend,
    propose,
)
from .test_confirm_outcomes import (
    CALL_ID,
    NO,
    USER,
    YES,
    SpyBackend,
    _answer,
    _propose,
    _propose_create,
)

QUOTE_PATH = PREPAYMENT_QUOTE_PATH
BUNDLE = "77777777-7777-4777-8777-777777777771"


def _quote(due: float, *, currency: str | None = "AUD", in_effect: bool = True) -> dict[str, Any]:
    """Go's ``PrepaymentQuote``."""
    body: dict[str, Any] = {
        "prepayment_due": due,
        "in_effect": in_effect,
        "lines": [
            {
                "service_id": SVC,
                "prepayment": {"type": "percentage", "value": 50},
                "prepayment_amount": due,
            }
        ],
    }
    if currency is not None:
        body["currency"] = currency
    return body


class QuotingServer(Server):
    """The shared backend double, plus the quote route."""

    def __init__(
        self,
        *args: Any,
        quote: Any = None,
        quote_status: int = 200,
        quote_raises: Exception | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.quote = _quote(0) if quote is None else quote
        self.quote_status = quote_status
        self.quote_raises = quote_raises

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == QUOTE_PATH:
            self.requests.append(request)
            if self.quote_raises is not None:
                raise self.quote_raises
            return httpx.Response(self.quote_status, json=self.quote)
        return super().__call__(request)

    @property
    def quotes(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == QUOTE_PATH]


# --- TC-001: one quote call, from the hold's own facts ------------------------------------------


async def test_tc001_the_quote_is_asked_once_with_the_holds_business_location_and_lines() -> None:
    server = QuotingServer(
        hold=_go_hold(
            note="Corner chair please",
            reminder_minutes=[1440, 60],
            lines=[
                {
                    **_line(65.0, 1),
                    "variant": {"id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaa1", "name": "Long"},
                }
            ],
        ),
        quote=_quote(20),
    )
    backend = make_backend(server)
    hold = await propose(backend)

    await backend.prepayment_quote(ALICE, hold)

    assert len(server.quotes) == 1
    request = server.quotes[0]
    assert request.method == "POST"
    assert request.headers["authorization"] == "Bearer tok-alice"
    import json

    assert json.loads(request.content) == {
        "business_id": BIZ,
        "location_id": LOC,
        "services": [
            {
                "service_id": SVC,
                "staff_id": STAFF_MARCUS,
                "variant_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaa1",
                "start_at": "2026-07-17T02:00:00Z",
            }
        ],
        "note": "Corner chair please",
        "reminder_minutes": [1440, 60],
    }


async def test_tc001_a_hold_with_no_note_reminders_variant_or_staff_omits_those_keys() -> None:
    line = _line(65.0, 1)
    del line["staff"]
    server = QuotingServer(hold=_go_hold(lines=[line]), quote=_quote(0))
    backend = make_backend(server)
    hold = await propose(backend)

    await backend.prepayment_quote(ALICE, hold)

    import json

    assert json.loads(server.quotes[0].content) == {
        "business_id": BIZ,
        "location_id": LOC,
        "services": [{"service_id": SVC, "start_at": "2026-07-17T02:00:00Z"}],
    }


async def test_tc001_a_bundle_hold_is_quoted_as_a_bundle_with_its_total_and_staff_pairs() -> None:
    server = QuotingServer(
        hold=_go_hold(
            bundle={"id": BUNDLE, "name": "Cut and finish", "total": 90.0},
            lines=[_line(50.0, 1), _line(45.0, 1, name="Beard trim")],
        ),
        quote=_quote(45),
    )
    backend = make_backend(server)
    hold = await propose(backend)

    await backend.prepayment_quote(ALICE, hold)

    import json

    assert json.loads(server.quotes[0].content) == {
        "business_id": BIZ,
        "location_id": LOC,
        "bundle_id": BUNDLE,
        "start_at": "2026-07-17T02:00:00Z",
        "accepted_total": 90.0,
        "staff": [
            {"service_id": SVC, "staff_id": STAFF_MARCUS},
            {"service_id": SVC, "staff_id": STAFF_MARCUS},
        ],
    }


# --- what the client makes of the answer ---------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (
            _quote(20),
            Prepayment(status=PrepaymentStatus.DUE, due=20.0, currency="AUD", total=65.0),
        ),
        (_quote(0), Prepayment(status=PrepaymentStatus.NONE)),
        (_quote(20, in_effect=False), Prepayment(status=PrepaymentStatus.NONE)),
        (_quote(0, in_effect=False), Prepayment(status=PrepaymentStatus.NONE)),
    ],
    ids=["due", "none-nothing-asked", "none-no-cards", "none-no-cards-zero"],
)
async def test_tc004_the_quote_becomes_a_typed_outcome(answer: Any, expected: Prepayment) -> None:
    server = QuotingServer(quote=answer)
    backend = make_backend(server)
    hold = await propose(backend)

    assert await backend.prepayment_quote(ALICE, hold) == expected


@pytest.mark.parametrize(
    "answer",
    [
        {"in_effect": True, "lines": []},
        {"prepayment_due": "twenty", "in_effect": True, "currency": "AUD", "lines": []},
        {"prepayment_due": -5, "in_effect": True, "currency": "AUD", "lines": []},
        {"prepayment_due": 20, "in_effect": True, "lines": []},
        ["not", "an", "object"],
    ],
    ids=["no-amount", "text-amount", "negative", "due-without-currency", "not-an-object"],
)
async def test_tc005_an_unreadable_quote_is_an_error_never_a_nothing_due(answer: Any) -> None:
    server = QuotingServer(quote=answer)
    backend = make_backend(server)
    hold = await propose(backend)

    with pytest.raises(BackendError):
        await backend.prepayment_quote(ALICE, hold)


@pytest.mark.parametrize("status", [404, 409, 422, 500, 502])
async def test_tc005_a_refused_quote_is_an_error_never_a_nothing_due(status: int) -> None:
    server = QuotingServer(quote={"error": "x"}, quote_status=status)
    backend = make_backend(server)
    hold = await propose(backend)

    with pytest.raises(BackendError):
        await backend.prepayment_quote(ALICE, hold)


async def test_tc005_a_quote_that_cannot_be_reached_is_an_error() -> None:
    server = QuotingServer(quote_raises=httpx.ConnectError("down"))
    backend = make_backend(server)
    hold = await propose(backend)

    with pytest.raises(BackendError):
        await backend.prepayment_quote(ALICE, hold)


async def test_tc005_a_hold_the_client_did_not_read_has_nothing_to_quote_from() -> None:
    server = QuotingServer(quote=_quote(20))
    backend = make_backend(server)
    hold = _parse_hold(_go_hold()).model_copy(update={"quote_basis": None})

    with pytest.raises(BackendError):
        await backend.prepayment_quote(ALICE, hold)

    assert server.quotes == []


def test_only_a_create_hold_carries_what_a_quote_needs() -> None:
    create = _parse_hold(_go_hold())
    assert create.quote_basis is not None

    cancel = _parse_hold(
        _go_hold(action="cancel", previous={"start_at": "2026-07-17T02:00:00Z"}, booking_ref="SQ_1")
    )
    assert cancel.action is HoldAction.CANCEL
    assert cancel.quote_basis is None
    assert cancel.prepayment is None
    # What the quote is asked from never rides in the tool artifact the gate and the model see.
    assert "quote_basis" not in create.model_dump(mode="json")


def test_the_stub_and_the_real_client_expose_the_same_quote_signature() -> None:
    import inspect

    stub = inspect.signature(StubBackend.prepayment_quote)
    real = inspect.signature(HttpBackend.prepayment_quote)

    assert list(stub.parameters.values()) == list(real.parameters.values())
    assert stub.return_annotation == real.return_annotation


async def test_the_stub_asks_for_nothing_unless_told_to() -> None:
    backend = StubBackend()
    hold = _parse_hold(_go_hold())

    assert (await backend.prepayment_quote(USER, hold)).status is PrepaymentStatus.NONE


# --- the readback, through the real graph --------------------------------------------------------


class QuotingBackend(SpyBackend):
    """A spy whose quote is scripted: a ``Prepayment`` to answer, or an exception to raise."""

    def __init__(self, quote: Prepayment | BaseException) -> None:
        super().__init__()
        self.quote = quote

    async def prepayment_quote(self, principal: Any, hold: Any) -> Prepayment:
        self.calls.append("prepayment_quote")
        if isinstance(self.quote, BaseException):
            raise self.quote
        return self.quote


def _due(due: float, total: float | None, currency: str = "AUD") -> Prepayment:
    return Prepayment(status=PrepaymentStatus.DUE, due=due, currency=currency, total=total)


async def _pending(graph: Any, config: dict) -> dict:
    state = await graph.aget_state(config)
    pending = state.values["pending_confirmation"]
    assert pending is not None
    return pending


async def test_tc001_one_quote_before_the_readback_and_none_after_the_yes_replays_the_node() -> (
    None
):
    backend = QuotingBackend(_due(20.0, 40.0))

    result, config, _model, graph = await _propose_create(backend, "u1:q001")

    assert "__interrupt__" in result
    assert backend.count("prepayment_quote") == 1
    assert backend.calls.index("create_hold") < backend.calls.index("prepayment_quote")
    assert backend.count("confirm_hold") == 0

    # A resume replays the node that holds the interrupt: the quote is not asked again. The quote
    # said money is due, so since #265 the yes is answered with the card sentence and the hold
    # is never confirmed (tests/unit/test_prepaid_gate.py owns that behaviour).
    await _answer(graph, config, YES)

    assert backend.count("prepayment_quote") == 1
    assert backend.count("confirm_hold") == 0


async def test_tc001_an_unclear_answer_loops_the_interrupt_without_asking_again() -> None:
    backend = QuotingBackend(_due(20.0, 40.0))

    result, config, _model, graph = await _propose_create(backend, "u1:q001b")
    again = await _answer(graph, config, "hmm")

    assert "__interrupt__" in again
    assert backend.count("prepayment_quote") == 1
    assert backend.count("confirm_hold") == 0


async def test_tc002_the_amount_and_currency_are_in_the_readback() -> None:
    backend = QuotingBackend(_due(20.0, 40.0))

    result, config, _model, graph = await _propose_create(backend, "u1:q002")

    pending = await _pending(graph, config)
    assert "twenty Australian dollars" in pending["summary"]
    assert pending["summary"].endswith("?")
    assert result["__interrupt__"][0].value["summary"] == pending["summary"]


async def test_tc002_the_outcome_is_recorded_on_the_pending_confirmation() -> None:
    backend = QuotingBackend(_due(20.0, 40.0))

    _result, config, _model, graph = await _propose_create(backend, "u1:q002b")

    pending = await _pending(graph, config)
    assert pending["prepayment"] == {
        "status": "due",
        "due": 20.0,
        "currency": "AUD",
        "total": 40.0,
    }


async def test_tc003_a_partial_prepayment_says_the_rest_is_paid_at_the_venue() -> None:
    backend = QuotingBackend(_due(20.0, 40.0))

    _result, config, _model, graph = await _propose_create(backend, "u1:q003a")

    summary = (await _pending(graph, config))["summary"]
    assert "twenty Australian dollars" in summary
    assert "the rest at the venue" in summary
    assert "paid in full" not in summary


async def test_tc003_a_full_prepayment_says_it_is_paid_in_full_now() -> None:
    backend = QuotingBackend(_due(40.0, 40.0))

    _result, config, _model, graph = await _propose_create(backend, "u1:q003b")

    summary = (await _pending(graph, config))["summary"]
    assert "forty Australian dollars" in summary
    assert "paid in full" in summary
    assert "the rest at the venue" not in summary
    assert "deposit" not in summary


async def test_tc003_a_price_that_is_only_a_starting_price_claims_neither() -> None:
    backend = QuotingBackend(_due(20.0, None))

    _result, config, _model, graph = await _propose_create(backend, "u1:q003c")

    summary = (await _pending(graph, config))["summary"]
    assert "twenty Australian dollars" in summary
    assert "the rest at the venue" not in summary
    assert "paid in full" not in summary


@pytest.mark.parametrize("label", ["nothing-asked", "no-cards"])
async def test_tc004_nothing_due_reads_back_as_it_always_did_and_a_yes_confirms_once(
    label: str,
) -> None:
    plain = SpyBackend()
    quoting = QuotingBackend(Prepayment(status=PrepaymentStatus.NONE))

    _r, plain_config, _m, plain_graph = await _propose_create(plain, f"u1:q004:{label}:plain")
    _r, config, _m, graph = await _propose_create(quoting, f"u1:q004:{label}")

    summary = (await _pending(graph, config))["summary"]
    # Word for word what the stub reads back with no quote at all (INV-009).
    assert summary == (await _pending(plain_graph, plain_config))["summary"]
    for word in ("deposit", "pay now", "paid in full", "at the venue", "to pay"):
        assert word not in summary
    assert (await _pending(graph, config))["prepayment"] == {
        "status": "none",
        "due": None,
        "currency": None,
        "total": None,
    }

    result = await _answer(graph, config, YES)

    assert quoting.count("prepayment_quote") == 1
    assert quoting.count("confirm_hold") == 1
    assert "__interrupt__" not in result


@pytest.mark.parametrize(
    "failure",
    [
        BackendError("the booking system did not answer in time; try again in a moment"),
        TimeoutError("quote timed out"),
        RuntimeError("boom at biz_salon_1"),
    ],
    ids=["backend-error", "timeout", "unexpected"],
)
async def test_tc005_a_quote_that_fails_states_no_amount_and_never_says_nothing_is_due(
    failure: BaseException,
) -> None:
    backend = QuotingBackend(failure)

    result, config, _model, graph = await _propose_create(backend, "u1:q005")

    assert "__interrupt__" in result, "a failed quote must not stop the booking being offered"
    pending = await _pending(graph, config)
    summary = pending["summary"]
    for word in ("deposit", "to pay", "paid in full", "at the venue", "no charge", "nothing"):
        assert word not in summary
    assert not re.search(r"\d", summary)
    assert pending["prepayment"]["status"] == "unknown"
    assert pending["prepayment"]["due"] is None
    # The exception's own text (an identifier) is not kept anywhere on the state.
    assert "biz_salon_1" not in repr(pending)
    assert backend.count("prepayment_quote") == 1

    # The caller's yes still goes to the hold confirm, exactly once.
    await _answer(graph, config, YES)
    assert backend.count("confirm_hold") == 1
    assert backend.count("prepayment_quote") == 1


def test_tc005_the_model_is_told_not_to_say_an_amount_or_that_nothing_is_due() -> None:
    unknown = _parse_hold(_go_hold()).model_copy(
        update={"prepayment": Prepayment(status=PrepaymentStatus.UNKNOWN)}
    )
    content = _hold_content(unknown)

    assert "do not state an amount" in content.lower()
    assert "nothing is due" in content.lower()  # named only to forbid it


def test_a_known_outcome_adds_no_instruction_to_what_the_model_reads() -> None:
    base = _parse_hold(_go_hold())
    plain = _hold_content(base)

    for prepayment in (
        Prepayment(status=PrepaymentStatus.NONE),
        _due(20.0, 40.0),
        None,
    ):
        assert _hold_content(base.model_copy(update={"prepayment": prepayment})) == plain


@pytest.mark.parametrize(
    ("due", "spoken"),
    [(17.35, "17.35"), (12345.67, "12345.67"), (0.5, "0.50"), (19.9, "19.90")],
)
async def test_tc042_the_amount_said_is_the_quotes_own_never_computed_or_rounded(
    due: float, spoken: str
) -> None:
    backend = QuotingBackend(_due(due, 20000.0, currency="USD"))

    _result, config, _model, graph = await _propose_create(backend, f"u1:q042:{due}")

    summary = (await _pending(graph, config))["summary"]
    assert f"{spoken} US dollars" in summary
    # Nothing derived from the price (for instance half of it) appears as an amount.
    amounts = re.findall(r"\d+(?:\.\d+)?", summary)
    assert [a for a in amounts if a != spoken and not re.fullmatch(r"20|17|2026", a)] == []


# --- the other actions ask nothing ---------------------------------------------------------------


@pytest.mark.parametrize("action", ["reschedule", "cancel", "join_waitlist"])
async def test_a_reschedule_cancel_or_waitlist_hold_makes_no_quote_call(action: str) -> None:
    backend = QuotingBackend(_due(20.0, 40.0))

    _result, config, graph = await _propose(backend, f"u1:q-other:{action}", action)

    assert backend.count("prepayment_quote") == 0
    pending = await _pending(graph, config)
    assert pending.get("prepayment") is None
    # Positive control: the same scripted quote IS asked for a create (on a fresh backend, since
    # the rescheduled and cancelled bookings above are seeded into this one's calendar).
    control = QuotingBackend(_due(20.0, 40.0))
    _r, _c, _m, _g = await _propose_create(control, f"u1:q-other-control:{action}")
    assert control.count("prepayment_quote") == 1


async def test_a_declined_prepaid_readback_releases_the_hold_and_asks_nothing_more() -> None:
    backend = QuotingBackend(_due(20.0, 40.0))

    _result, config, _model, graph = await _propose_create(backend, "u1:q-no")
    result = await _answer(graph, config, NO)

    assert backend.count("prepayment_quote") == 1
    assert backend.count("confirm_hold") == 0
    assert backend.count("release_hold") == 1
    answers = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert any(m.tool_call_id == CALL_ID for m in answers)
