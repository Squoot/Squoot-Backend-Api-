"""A prepaid booking is never confirmed through the hold confirm (#265).

Feature ``concierge-prepaid-checkout``, ai surface: TC-006, TC-007, TC-008, TC-039 and TC-048,
TC-056 (their ai part). INV-003 (the refusal is Go's, unchanged) and INV-004 (nothing pays).

Two layers, both through the real graph (``build_graph`` with a scripted model):

* a spy over ``StubBackend`` that counts what the brain asked the backend for. Assertions are
  COUNTS: LangGraph replays nodes on resume, so a sentence, a quote or a confirm inside the
  interrupt loop that doubled would show as a count of two, and an absence proven only by final
  state may simply never have been reached;
* the real ``HttpBackend`` over ``httpx.MockTransport``, asserting the PATHS requested, so a
  concierge path that reached the regular create, the booking-payment route or anything that pays
  would be a path in the list.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import build_graph
from concierge.tools.backend import BackendError
from concierge.tools.backend_http import HOLDS_PATH, PREPAYMENT_QUOTE_PATH
from concierge.tools.contracts import Prepayment, PrepaymentStatus
from concierge.tools.prepaid import approval_request_sentence, known_prepaid
from concierge.tools.principal import Principal
from concierge.tools.refusals import refusal

from ._caller_picked import caller_picked
from .test_confirm_outcomes import (
    CALL_ID,
    NO,
    SEARCH_CALL,
    USER,
    YES,
    ScriptedModel,
    SpyBackend,
    _answer,
    _config,
    _hold_call,
)
from .test_go_contract_fixtures import (
    ALICE,
    BLOOM,
    CREATE_CALL,
    VALLEY,
    GoServer,
    load,
    make_backend,
    wire,
)
from .test_go_contract_fixtures import ScriptedModel as GoScriptedModel  # noqa: F401  (same double)


def _due(due: float, total: float | None, currency: str = "AUD") -> Prepayment:
    return Prepayment(status=PrepaymentStatus.DUE, due=due, currency=currency, total=total)


NONE = Prepayment(status=PrepaymentStatus.NONE)
CARD = "card"


class QuotingBackend(SpyBackend):
    """A spy whose quotes are scripted in order: a ``Prepayment`` to answer or an exception to
    raise. Once the script runs out the last answer repeats. ``confirm_raises`` is what the hold
    confirm answers (``prepayment_required``), counted like every other call."""

    def __init__(
        self, *quotes: Prepayment | BaseException, confirm_raises: BaseException | None = None
    ) -> None:
        super().__init__(confirm_raises=confirm_raises)
        self.quotes = list(quotes)

    async def prepayment_quote(self, principal: Any, hold: Any) -> Prepayment:
        self.calls.append("prepayment_quote")
        answer = self.quotes.pop(0) if len(self.quotes) > 1 else self.quotes[0]
        if isinstance(answer, BaseException):
            raise answer
        return answer


def _prepayment_required() -> BackendError:
    return refusal("prepayment_required")


async def _start(
    backend: SpyBackend, thread: str, modality: str | None = None
) -> tuple[dict, dict, ScriptedModel, Any]:
    """Search, then a create proposal at the slot. Returns (result, config, model, graph)."""
    model = ScriptedModel([AIMessage(content="", tool_calls=[SEARCH_CALL])])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    config = _config(thread, modality)
    first = await graph.ainvoke({"messages": [], "pending_confirmation": None}, config=config)
    reply = next(m for m in first["messages"] if getattr(m, "tool_call_id", "") == "call_search_1")
    provider = json.loads(reply.content)[0]
    hold = _hold_call(provider["business_id"], provider["location_id"])
    model._responses.append(AIMessage(content="", tool_calls=[hold]))
    result = await graph.ainvoke(
        {"messages": caller_picked(hold), "pending_confirmation": None}, config=config
    )
    assert "__interrupt__" in result
    return result, config, model, graph


def _gate(result: dict) -> dict:
    """The live interrupt's payload: what every client is shown."""
    return dict(result["__interrupt__"][0].value)


async def _pending(graph: Any, config: dict) -> dict:
    state = await graph.aget_state(config)
    pending = state.values["pending_confirmation"]
    assert pending is not None
    return pending


def _answers(result: dict) -> list[ToolMessage]:
    return [
        m for m in result["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == CALL_ID
    ]


# --- TC-008 / EC-012: a yes to a known-prepaid booking sends the approval request ------------------


@pytest.mark.parametrize("yes", ["yes", "yeah, go ahead", YES], ids=["typed", "typed-long", "tap"])
async def test_tc008_a_typed_yes_or_a_book_tap_never_confirms_and_sends_the_approval_request(
    yes: Any,
) -> None:
    backend = QuotingBackend(_due(20.0, 40.0))
    _result, config, model, graph = await _start(backend, "u1:p008", "text")
    model_calls = model.calls

    result = await _answer(graph, config, yes)

    assert backend.count("confirm_hold") == 0
    assert backend.count("release_hold") == 0
    assert "__interrupt__" in result
    gate = _gate(result)
    said = gate["assistant_reply"]
    assert "sent it to your phone to approve" in said
    assert "twenty Australian dollars" in said  # the backend's quote, said, never worked out
    assert "booked" not in said.lower()
    assert "on your screen" not in said and "Pay and book" not in said
    # The hold stays open, readable by the app, and the same gate is the one still live.
    pending = await _pending(graph, config)
    assert gate["hold_id"] == pending["hold_id"]
    assert not _answers(result)  # the held call is still unanswered: confirm answers it once
    assert model.calls == model_calls  # the sentence is fixed text, not a model call


async def test_tc008_a_spoken_yes_sends_the_approval_request_and_names_no_screen() -> None:
    backend = QuotingBackend(_due(20.0, 40.0))
    _result, config, _model, graph = await _start(backend, "u1:p008v", "voice")

    result = await _answer(graph, config, "yes")  # voice arrives as the resume value, as a string

    assert backend.count("confirm_hold") == 0
    said = _gate(result)["assistant_reply"]
    assert "sent it to your phone to approve" in said
    assert "on your screen" not in said and "Pay and book" not in said
    assert "twenty Australian dollars" in said


# --- TC-007: zero confirms over any number of turns ----------------------------------------------


async def test_tc007_many_yes_turns_and_unclear_answers_never_confirm_and_never_double() -> None:
    backend = QuotingBackend(_due(20.0, 40.0))
    _result, config, model, graph = await _start(backend, "u1:p007", "text")
    calls_at_the_gate = model.calls

    sentences = []
    for turn, answer in enumerate(["yes", "yes", "hmm", "yes", YES, "yes please", "okay"]):
        result = await _answer(graph, config, answer)
        assert "__interrupt__" in result, (turn, answer)
        gate = _gate(result)
        sentences.append(gate["assistant_reply"])
        # One live interrupt for the one open hold, every turn.
        assert gate["hold_id"] == (await _pending(graph, config))["hold_id"]
        assert backend.count("confirm_hold") == 0, (turn, answer)

    assert backend.count("prepayment_quote") == 1  # the replays never ask again
    assert backend.count("create_hold") == 1
    assert backend.count("release_hold") == 0
    # Each yes was answered with the approval sentence exactly once, never twice in one reply.
    for index, answer in enumerate(["yes", "yes", "hmm", "yes", YES, "yes please", "okay"]):
        if answer == "hmm":
            assert "sent it to your phone" not in sentences[index]  # the side model's own re-ask
        else:
            assert sentences[index].count("sent it to your phone") == 1, sentences[index]
    # Only the one unclear answer reached the side model, once, however many resumes replayed it.
    assert model.calls == calls_at_the_gate + 1


async def test_tc007_a_no_still_declines_and_releases_once() -> None:
    backend = QuotingBackend(_due(20.0, 40.0))
    _result, config, _model, graph = await _start(backend, "u1:p007n", "text")
    await _answer(graph, config, "yes")
    await _answer(graph, config, "yes")

    result = await _answer(graph, config, NO)

    assert backend.count("release_hold") == 1
    assert backend.count("confirm_hold") == 0
    assert "__interrupt__" not in result
    answers = _answers(result)
    assert len(answers) == 1 and "declined" in str(answers[0].content)
    assert (await graph.aget_state(config)).values["pending_confirmation"] is None


async def test_tc007_yes_with_a_new_request_still_releases_and_books_nothing() -> None:
    backend = QuotingBackend(_due(20.0, 40.0))
    _result, config, _model, graph = await _start(backend, "u1:p007r", "text")

    result = await _answer(graph, config, "yes, make it Tuesday instead")

    assert backend.count("confirm_hold") == 0
    assert backend.count("release_hold") == 1
    assert "__interrupt__" not in result


# --- nothing due: today's behaviour, unchanged (INV-009) -----------------------------------------


async def test_nothing_due_a_yes_confirms_once_as_it_always_did() -> None:
    backend = QuotingBackend(NONE)
    _result, config, _model, graph = await _start(backend, "u1:p009", "text")

    result = await _answer(graph, config, "yes")

    assert backend.count("confirm_hold") == 1
    assert "__interrupt__" not in result


async def test_a_quote_that_could_not_be_read_still_sends_the_yes_to_the_hold_confirm() -> None:
    backend = QuotingBackend(BackendError("quote down"))
    _result, config, _model, graph = await _start(backend, "u1:p010", "text")

    await _answer(graph, config, "yes")

    assert backend.count("confirm_hold") == 1  # EC-004: only the confirm's refusal says prepaid


# --- TC-006 / EC-004: the confirm answers prepayment_required ------------------------------------


async def test_tc006_the_refusal_asks_a_new_quote_says_the_amount_and_never_confirms_again() -> (
    None
):
    backend = QuotingBackend(
        BackendError("quote down"), _due(20.0, 40.0), confirm_raises=_prepayment_required()
    )
    _result, config, model, graph = await _start(backend, "u1:p006", "text")
    assert backend.count("prepayment_quote") == 1
    model_calls = model.calls

    result = await _answer(graph, config, "yes")

    assert backend.calls.count("confirm_hold") == 1
    assert backend.count("prepayment_quote") == 2  # a NEW quote, asked once
    assert backend.count("release_hold") == 0  # the hold stays open, the app can still pay from it
    assert "__interrupt__" in result
    said = _gate(result)["assistant_reply"]
    assert "twenty Australian dollars" in said and "deposit" in said
    assert "sent it to your phone to approve" in said
    pending = await _pending(graph, config)
    assert pending["prepayment"] == {
        "status": "due",
        "due": 20.0,
        "currency": "AUD",
        "total": 40.0,
    }
    assert known_prepaid(pending)
    assert not _answers(result)
    assert model.calls == model_calls

    # From then on: no second confirm, ever, however many yes turns follow.
    for answer in ["yes", "yes", YES, "hmm", "yes"]:
        again = await _answer(graph, config, answer)
        assert "__interrupt__" in again
    assert backend.count("confirm_hold") == 1
    assert backend.count("prepayment_quote") == 2
    assert backend.count("release_hold") == 0


async def test_tc006_a_second_quote_that_is_also_unreadable_says_no_amount_and_still_never_confirms() -> (  # noqa: E501
    None
):
    backend = QuotingBackend(BackendError("quote down"), confirm_raises=_prepayment_required())
    _result, config, _model, graph = await _start(backend, "u1:p006u", "text")

    result = await _answer(graph, config, "yes")

    assert backend.count("prepayment_quote") == 2
    said = _gate(result)["assistant_reply"]
    assert "sent it to your phone to approve" in said
    assert not any(ch.isdigit() for ch in said)
    for amount_word in ("dollar", "deposit", "nothing", "no charge", "free"):
        assert amount_word not in said.lower()
    pending = await _pending(graph, config)
    assert pending["prepayment"]["status"] == "unknown"  # never "nothing due"
    assert known_prepaid(pending)  # but the refusal made it a prepaid booking
    for answer in ["yes", YES, "yes"]:
        assert "__interrupt__" in await _answer(graph, config, answer)
    assert backend.count("confirm_hold") == 1
    assert backend.count("release_hold") == 0


async def test_tc006_a_quote_that_said_nothing_is_due_but_the_confirm_refused_is_not_nothing_due() -> (  # noqa: E501
    None
):
    backend = QuotingBackend(NONE, confirm_raises=_prepayment_required())
    _result, config, _model, graph = await _start(backend, "u1:p006n", "text")

    result = await _answer(graph, config, "yes")

    said = _gate(result)["assistant_reply"]
    assert "sent it to your phone to approve" in said and "nothing" not in said.lower()
    assert (await _pending(graph, config))["prepayment"]["status"] == "unknown"
    assert backend.count("confirm_hold") == 1
    await _answer(graph, config, "yes")
    assert backend.count("confirm_hold") == 1


async def test_tc006_the_refused_yes_by_voice_sends_the_approval_request() -> None:
    backend = QuotingBackend(
        BackendError("quote down"), _due(40.0, 40.0), confirm_raises=_prepayment_required()
    )
    _result, config, _model, graph = await _start(backend, "u1:p006v", "voice")

    result = await _answer(graph, config, "yes")

    said = _gate(result)["assistant_reply"]
    assert "sent it to your phone to approve" in said and "paid in full" in said
    assert "on your screen" not in said
    assert "forty Australian dollars" in said


async def test_a_no_after_the_refusal_declines_and_releases_the_open_hold() -> None:
    backend = QuotingBackend(
        BackendError("quote down"), _due(20.0, 40.0), confirm_raises=_prepayment_required()
    )
    _result, config, _model, graph = await _start(backend, "u1:p006d", "text")
    await _answer(graph, config, "yes")

    result = await _answer(graph, config, NO)

    assert backend.count("release_hold") == 1
    assert len(_answers(result)) == 1
    assert (await graph.aget_state(config)).values["pending_confirmation"] is None


async def test_a_refused_hold_of_another_action_is_not_made_prepaid() -> None:
    """Only a create can be prepaid: another action's refusal keeps its old, releasing path."""
    backend = QuotingBackend(NONE, confirm_raises=BackendError("refused", code="slot_taken"))
    _result, config, _model, graph = await _start(backend, "u1:p006x", "text")

    result = await _answer(graph, config, "yes")

    assert backend.count("release_hold") == 1
    assert "__interrupt__" not in result
    assert backend.count("prepayment_quote") == 1


# --- the sentences ---------------------------------------------------------------------------------


def test_the_approval_sentence_is_fixed_text_that_never_claims_a_booking_or_a_payment() -> None:
    for prepayment in (
        _due(20.0, 40.0),
        _due(40.0, 40.0),
        _due(20.0, None),
        Prepayment(status=PrepaymentStatus.UNKNOWN),
        None,
    ):
        said = approval_request_sentence(prepayment).lower()
        assert "approve" in said
        for claim in ("is booked", "you're booked", "i've booked", "paid for you", "done"):
            assert claim not in said
        assert "screen" not in said


def test_the_approval_sentence_says_the_backends_amount_as_the_readback_does() -> None:
    assert "a deposit of twenty Australian dollars" in approval_request_sentence(_due(20.0, 40.0))
    assert "forty Australian dollars to pay now, paid in full" in approval_request_sentence(
        _due(40.0, 40.0)
    )
    assert "17.35 US dollars to pay now" in approval_request_sentence(_due(17.35, None, "USD"))


@pytest.mark.parametrize(
    ("pending", "expected"),
    [
        ({"prepayment": {"status": "due", "due": 20.0, "currency": "AUD", "total": 40.0}}, True),
        ({"prepayment": {"status": "none"}}, False),
        ({"prepayment": {"status": "unknown"}}, False),
        ({"prepayment": None}, False),
        ({}, False),
        ({"prepayment": {"status": "unknown"}, "prepayment_required": True}, True),
        ({"prepayment": None, "prepayment_required": True}, True),
    ],
)
def test_known_prepaid_is_a_due_quote_or_a_prepayment_required_refusal(
    pending: dict, expected: bool
) -> None:
    assert known_prepaid(pending) is expected  # type: ignore[arg-type]


# --- TC-039 / INV-004: the real client, asserting the paths requested ------------------------------

QUOTE_ANSWER_DUE = {
    "prepayment_due": 110,
    "in_effect": True,
    "currency": "AUD",
    "lines": [],
}
HOLD_ID_PATH = HOLDS_PATH + "/"


class PrepaidServer(GoServer):
    """Go, with the quote route, the hold read and a confirm that answers ``prepayment_required``.

    ``quote_answers`` is consumed in order, the last one repeating: a status int is an error
    answer, a dict is the quote. ``paths`` is every request made as ``METHOD /path``.
    """

    def __init__(self, *quote_answers: int | dict[str, Any], confirm_refuses: bool = True) -> None:
        super().__init__(propose="create_hold_create", release="delete_204")
        self.quote_answers = list(quote_answers)
        self.confirm_refuses = confirm_refuses

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == PREPAYMENT_QUOTE_PATH:
            self.requests.append(request)
            answer = (
                self.quote_answers.pop(0) if len(self.quote_answers) > 1 else self.quote_answers[0]
            )
            if isinstance(answer, int):
                return httpx.Response(answer, json={"error": "down", "code": "internal"})
            return httpx.Response(200, json=answer)
        if request.method == "GET" and path.startswith(HOLD_ID_PATH):
            self.requests.append(request)
            return wire(load("get_hold"))
        if request.method == "POST" and path.endswith("/confirm"):
            self.requests.append(request)
            if self.confirm_refuses:
                return httpx.Response(
                    409,
                    json={
                        "error": "this booking needs a prepayment, which can be paid in the app",
                        "code": "prepayment_required",
                    },
                )
            return wire(load("confirm_create"))
        return super().__call__(request)

    @property
    def paths(self) -> list[str]:
        return [f"{r.method} {r.url.path}" for r in self.requests]

    def count(self, suffix: str) -> int:
        return len([p for p in self.paths if p.endswith(suffix)])


async def _drive(server: PrepaidServer, thread: str, answers: list[Any]) -> list[dict]:
    """Propose the create over the real client, then answer the gate once per ``answers``."""
    from concierge.config import LOCATION_CONFIG_KEY
    from concierge.tools.handles import conversation_id_of, get_handle_store
    from concierge.tools.principal import PRINCIPAL_CONFIG_KEY

    backend = make_backend(server)
    # The recorded hold expires at 2026-10-07T09:05Z. Read on the wall clock it is long over, and a
    # yes to a hold that ran out is never approved (#274), so the real client reads the minute the
    # hold was made.
    backend._now = lambda: datetime(2026, 10, 7, 9, 0, tzinfo=UTC)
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
    results = [
        await graph.ainvoke(
            {"messages": caller_picked(hold), "pending_confirmation": None}, config=config
        )
    ]
    assert "__interrupt__" in results[0]
    for answer in answers:
        results.append(await graph.ainvoke(Command(resume=answer), config=config))
    return results


def _nothing_pays(server: PrepaidServer) -> None:
    """INV-004 / TC-039: no request the concierge made is a booking, a payment or a pay route."""
    for request in server.requests:
        path = request.url.path.rstrip("/")
        assert path != "/v1/me/appointments", server.paths  # the regular create
        assert not path.endswith("/payment"), server.paths  # the booking-payment route
        assert "/pay" not in path and "/checkout" not in path and "/stripe" not in path, (
            server.paths
        )
        if request.method != "GET":
            assert (
                path
                in (
                    HOLDS_PATH,
                    PREPAYMENT_QUOTE_PATH,
                )
                or path.startswith(HOLD_ID_PATH)
                or "schedule-check" in path
            ), server.paths


async def test_tc039_a_known_prepaid_hold_over_the_real_client_makes_no_confirm_and_no_payment() -> (  # noqa: E501
    None
):
    server = PrepaidServer(QUOTE_ANSWER_DUE)

    results = await _drive(server, "p039:known", ["yes", {"confirmed": True}, "yes", "hmm", "yes"])

    for result in results:
        assert "__interrupt__" in result
    assert server.count("/confirm") == 0
    assert server.count("prepayment-quote") == 1
    assert len(server.releases) == 0
    _nothing_pays(server)
    said = dict(results[1]["__interrupt__"][0].value)["assistant_reply"]
    assert "110 Australian dollars" in said or "one hundred and ten" in said or "110" in said


async def test_tc039_and_tc006_the_refusal_over_the_real_client_requotes_once_and_never_confirms_twice() -> (  # noqa: E501
    None
):
    server = PrepaidServer(500, QUOTE_ANSWER_DUE)

    results = await _drive(server, "p039:refused", ["yes", "yes", {"confirmed": True}, "yes"])

    for result in results:
        assert "__interrupt__" in result
    assert server.count("/confirm") == 1  # Go's refusal, once; its answer is unchanged (INV-003)
    assert server.count("prepayment-quote") == 2
    assert len(server.releases) == 0  # the hold stays active for the app to pay from
    # The new quote is asked from the hold as Go holds it: a read of the hold, then the quote.
    order = [
        p
        for p in server.paths
        if "prepayment-quote" in p or p.endswith("/confirm") or p.startswith("GET " + HOLD_ID_PATH)
    ]
    quote = f"POST {PREPAYMENT_QUOTE_PATH}"
    assert len(order) == 4
    assert order[0] == order[3] == quote
    assert order[1].startswith("POST " + HOLD_ID_PATH) and order[1].endswith("/confirm")
    assert order[2].startswith("GET " + HOLD_ID_PATH)
    _nothing_pays(server)
    said = dict(results[1]["__interrupt__"][0].value)["assistant_reply"]
    assert "110" in said


async def test_tc039_a_requote_that_cannot_read_the_hold_says_no_amount_and_never_confirms_again() -> (  # noqa: E501
    None
):
    server = PrepaidServer(500)

    results = await _drive(server, "p039:blind", ["yes", "yes", "yes"])

    for result in results:
        assert "__interrupt__" in result
    assert server.count("/confirm") == 1
    said = dict(results[1]["__interrupt__"][0].value)["assistant_reply"]
    assert not any(ch.isdigit() for ch in said)
    _nothing_pays(server)


async def test_tc039_nothing_due_over_the_real_client_still_confirms_once() -> None:
    """The positive control for the path list: the same server, nothing owed, does confirm."""
    server = PrepaidServer(
        {"prepayment_due": 0, "in_effect": False, "lines": []}, confirm_refuses=False
    )

    results = await _drive(server, "p039:control", ["yes"])

    assert server.count("/confirm") == 1
    assert "__interrupt__" not in results[-1]  # the gate resolved: it booked
    _nothing_pays(server)  # and the path list does not flag a confirm, so it only flags payments


# --- the requote seam -------------------------------------------------------------------------------


async def test_the_capability_says_a_due_requote_and_reads_anything_else_as_unknown(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from concierge.tools import capabilities
    from concierge.tools.backend import StubBackend

    class Backend(StubBackend):
        def __init__(self, answer: Prepayment | BaseException) -> None:
            super().__init__()
            self.answer = answer

        async def requote_hold(self, principal: Any, hold_id: str) -> Prepayment:
            if isinstance(self.answer, BaseException):
                raise self.answer
            return self.answer

    due = _due(20.0, 40.0)
    assert await capabilities.requote_hold(USER, Backend(due), "h") == due
    unknown = Prepayment(status=PrepaymentStatus.UNKNOWN)
    assert await capabilities.requote_hold(USER, Backend(NONE), "h") == unknown
    assert await capabilities.requote_hold(USER, Backend(unknown), "h") == unknown
    with caplog.at_level("WARNING"):
        failed = await capabilities.requote_hold(
            USER, Backend(BackendError("secret text for Alice")), "h"
        )
    assert failed == unknown
    assert "BackendError" in caplog.text and "secret text" not in caplog.text


async def test_the_stub_requotes_only_the_callers_own_open_hold() -> None:
    from concierge.tools.backend import HoldExpired

    backend = QuotingBackend(_due(20.0, 40.0))
    _result, _config_, _model, _graph = await _start(backend, "u1:stub", "text")
    held = next(iter(backend._holds))

    assert await backend.requote_hold(USER, held) == _due(20.0, 40.0)
    with pytest.raises(HoldExpired):
        await backend.requote_hold(USER, "nope")
    with pytest.raises(HoldExpired):
        await backend.requote_hold(Principal(user_id="someone-else"), held)


async def test_the_http_requote_reads_the_hold_then_quotes_and_nothing_else() -> None:
    server = PrepaidServer(QUOTE_ANSWER_DUE)
    backend = make_backend(server)

    prepayment = await backend.requote_hold(ALICE, "acda46c9-d45a-4ad3-942a-def792327a47")

    assert prepayment.status is PrepaymentStatus.DUE and prepayment.due == 110
    assert server.paths == [
        "GET /v1/me/booking-holds/acda46c9-d45a-4ad3-942a-def792327a47",
        f"POST {PREPAYMENT_QUOTE_PATH}",
    ]


async def test_the_http_requote_of_a_hold_it_cannot_read_raises_and_quotes_nothing() -> None:
    server = PrepaidServer(QUOTE_ANSWER_DUE)
    backend = make_backend(server)
    unreadable = Principal(user_id="usr_alice")  # no sign-in: nothing may be asked

    with pytest.raises(BackendError):
        await backend.requote_hold(unreadable, "acda46c9-d45a-4ad3-942a-def792327a47")

    assert server.paths == []
