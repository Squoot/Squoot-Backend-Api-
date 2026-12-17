"""Contract tests, written from the OUTSIDE in — not from the implementation.

Two external contracts define correctness here, and both are enforced independently of how
``graph.py`` happens to be written:

1. **The AWS Bedrock Converse API rules** (what real Bedrock rejects with ``ValidationException``):
   the conversation must start with a user turn, the model must be invoked with a user turn last,
   and every ``toolUse`` block in an assistant turn must be answered by EXACTLY one ``toolResult``
   in the immediately following user turn — no duplicates, no orphans, none missing.
   ``ChatBedrockConverse`` merges consecutive user-role messages (Human/Tool) into a single turn,
   which the validator mirrors. The validator sits where Bedrock sits — inside the model — so any
   history the graph would send to real Bedrock is checked at exactly the point Bedrock would
   reject it. Scripted-model tests that don't do this pass on histories real Bedrock refuses.

2. **The product spec** (ADR-0008, FR-035…038, FR-065, INV-005/006): nothing books without an
   explicit yes; a no releases the hold; an unclear answer books nothing, loses nothing, and leaves
   the user a live way to answer; a failure (expired hold, stale tap) degrades into a recoverable
   turn, never a crash or a double booking.

The validator's own sensitivity is proven by the ``test_validator_rejects_*`` meta-tests: it fails
the exact history shapes these bugs produce, so a regression cannot pass silently.
"""

from __future__ import annotations

import base64
import json
from collections import Counter
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.api import create_app
from concierge.brain.graph import build_graph
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import BookingStatus
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from tests.unit._a2ui import CAPS, book, card_kinds

NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 17, 15, 0, tzinfo=UTC)
USER = Principal(user_id="u1")


def _hold_call(call_id: str = "call_hold_1") -> dict:
    return {
        "name": "hold_create_booking",
        "args": {
            "business_id": "biz_salon_1",
            # A service the stub's catalog actually lists. The backend refuses one a business does
            # not sell (see StubBackend._resolve_service), so a placeholder name would fail the hold
            # here for a reason that has nothing to do with what these tests are about.
            "service": "Men's Haircut",
            "staff_name": "Geoffrey",
            "start_at": SLOT.isoformat(),
            # biz_salon_1 spans two locations (Brisbane + Dubai); these tests are not about
            # location disambiguation, so pin the one they have always implicitly meant.
            "location_id": "loc_bne_valley",
        },
        "id": call_id,
        "type": "tool_call",
    }


def _read_call(call_id: str = "call_read_1") -> dict:
    return {
        "name": "search_providers",
        "args": {"query": ""},
        "id": call_id,
        "type": "tool_call",
    }


# --------------------------------------------------------------------------------------
# The Converse-contract validator: written from the AWS API rules, not from graph.py.
# --------------------------------------------------------------------------------------


def _converse_turns(messages: list[BaseMessage]) -> list[tuple[str, list[BaseMessage]]]:
    """Group a LangChain history the way ``ChatBedrockConverse`` converts it for the wire.

    System messages travel out-of-band (the ``system`` field). ``AIMessage`` becomes an assistant
    turn; ``HumanMessage`` and ``ToolMessage`` both become user-role content, and consecutive
    user-role messages are merged into ONE user turn — which is exactly why answering a single
    ``toolUse`` with two ``ToolMessage``s puts two ``toolResult`` blocks in one turn.
    """
    turns: list[tuple[str, list[BaseMessage]]] = []
    for message in messages:
        if isinstance(message, SystemMessage):
            continue
        role = "assistant" if isinstance(message, AIMessage) else "user"
        if turns and turns[-1][0] == role:
            turns[-1][1].append(message)
        else:
            turns.append((role, [message]))
    return turns


def assert_converse_valid(messages: list[BaseMessage], where: str = "") -> None:
    """Assert real Bedrock would accept this exact history (or fail like Bedrock would)."""
    turns = _converse_turns(messages)
    assert turns, f"{where}: empty conversation"
    assert turns[0][0] == "user", (
        f"{where}: Converse requires the conversation to begin with a user turn, "
        f"got {type(turns[0][1][0]).__name__}"
    )
    assert turns[-1][0] == "user", (
        f"{where}: the model must be invoked with a user turn last — an assistant turn last "
        "means the graph is asking the model to continue its own message"
    )

    for i, (role, turn) in enumerate(turns):
        if role != "assistant":
            continue
        tool_use_ids = [
            call["id"]
            for message in turn
            if isinstance(message, AIMessage)
            for call in message.tool_calls
        ]
        results: Counter[str] = Counter()
        if i + 1 < len(turns):
            for message in turns[i + 1][1]:
                if isinstance(message, ToolMessage):
                    results[message.tool_call_id] += 1

        for tool_use_id in tool_use_ids:
            assert results[tool_use_id] == 1, (
                f"{where}: toolUse {tool_use_id!r} answered {results[tool_use_id]} time(s) in the "
                f"following user turn — Converse requires exactly one toolResult per toolUse "
                f"(0 breaks the thread; 2 is the duplicate-answer ValidationException)"
            )
        orphans = set(results) - set(tool_use_ids)
        assert not orphans, (
            f"{where}: toolResult(s) {sorted(orphans)} answer no toolUse in the preceding "
            "assistant turn — Converse rejects orphan toolResults"
        )


class BedrockContractModel:
    """A scripted model that enforces the Converse contract on EVERY input it receives.

    This stand-in sits exactly where real Bedrock sits, so an invalid history fails the test at
    the same point a live run would raise ``ValidationException`` — including histories produced
    turns later, which single-turn assertions never see.
    """

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.histories: list[list[BaseMessage]] = []

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        body = [m for m in list(messages) if not isinstance(m, SystemMessage)]
        self.histories.append(body)
        assert_converse_valid(body, where=f"model call #{len(self.histories)}")
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else I can help with?")


# --------------------------------------------------------------------------------------
# Meta-tests: prove the validator rejects the exact shapes the known bugs produce.
# --------------------------------------------------------------------------------------


def test_validator_rejects_a_double_answered_tool_use() -> None:
    """The duplicate-toolResult shape: gate answers the held call AND confirm answers it again."""
    history: list[BaseMessage] = [
        HumanMessage("book a haircut"),
        AIMessage(content="", tool_calls=[_hold_call()]),
        ToolMessage(content="Reserved, not yet booked", tool_call_id="call_hold_1"),
        ToolMessage(content="Done — committed", tool_call_id="call_hold_1"),
    ]
    with pytest.raises(AssertionError, match="answered 2"):
        assert_converse_valid(history)


def test_validator_rejects_an_unanswered_tool_use() -> None:
    """The dropped-sibling shape: one call in a batch never gets a result."""
    history: list[BaseMessage] = [
        HumanMessage("book a haircut"),
        AIMessage(content="", tool_calls=[_read_call(), _hold_call()]),
        ToolMessage(content="found salons", tool_call_id="call_read_1"),
        HumanMessage("yes"),
    ]
    with pytest.raises(AssertionError, match="answered 0"):
        assert_converse_valid(history)


def test_validator_rejects_an_orphan_tool_result() -> None:
    """A ToolMessage answering a call id the preceding assistant turn never made."""
    history: list[BaseMessage] = [
        HumanMessage("book a haircut"),
        AIMessage(content="", tool_calls=[_hold_call()]),
        ToolMessage(content="ok", tool_call_id="call_hold_1"),
        AIMessage(content="Booked!"),
        ToolMessage(content="Done — committed", tool_call_id="call_hold_1"),
    ]
    with pytest.raises(AssertionError, match="orphan"):
        assert_converse_valid(history)


def test_validator_accepts_a_correct_round_trip() -> None:
    history: list[BaseMessage] = [
        HumanMessage("find a salon"),
        AIMessage(content="", tool_calls=[_read_call()]),
        ToolMessage(content="found salons", tool_call_id="call_read_1"),
    ]
    assert_converse_valid(history)


# --------------------------------------------------------------------------------------
# Graph scenarios: the real graph, with the contract enforced at the model boundary.
# --------------------------------------------------------------------------------------


def _graph(model: BedrockContractModel, backend: StubBackend):
    return build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)


def _config(thread: str) -> dict:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}


async def _say(graph: Any, config: dict, text: str) -> dict:
    """A fresh user turn, shaped exactly as the API layer submits it."""
    return await graph.ainvoke({"messages": [HumanMessage(content=text)]}, config=config)


async def test_booking_yes_flow_books_once_with_a_bedrock_valid_history() -> None:
    model = BedrockContractModel(
        [AIMessage(content="", tool_calls=[_hold_call()]), AIMessage(content="Booked!")]
    )
    backend = StubBackend(now=NOW)
    graph = _graph(model, backend)
    config = _config("u1:yes-flow")

    paused = await _say(graph, config, "book me a haircut with Geoffrey at 3pm")
    assert "__interrupt__" in paused
    assert await backend.my_bookings(USER) == [], "nothing may commit before the explicit yes"

    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)

    bookings = await backend.my_bookings(USER)
    assert len(bookings) == 1
    assert bookings[0].status is BookingStatus.CONFIRMED
    assert backend._holds == {}, "a committed hold must not linger"
    assert len(model.histories) >= 2, "the model must be consulted again after the commit"


async def test_decline_flow_releases_the_hold_with_a_bedrock_valid_history() -> None:
    model = BedrockContractModel(
        [AIMessage(content="", tool_calls=[_hold_call()]), AIMessage(content="No problem.")]
    )
    backend = StubBackend(now=NOW)
    graph = _graph(model, backend)
    config = _config("u1:no-flow")

    await _say(graph, config, "book me a Men's Haircut with Geoffrey at 3pm")
    await graph.ainvoke(Command(resume={"confirmed": False}), config=config)

    assert await backend.my_bookings(USER) == []
    assert backend._holds == {}, "a declined hold must be released immediately, not left to expire"


async def test_repeated_unclear_answers_then_yes_books_exactly_once() -> None:
    """FR-065: unclear books nothing and loses nothing — however many times it happens.

    The user hesitates twice, then says yes. Throughout: no booking, the hold stays open, the
    thread stays answerable, and the eventual yes commits exactly one booking. The model history
    stays Bedrock-valid at every model call.
    """
    model = BedrockContractModel(
        [AIMessage(content="", tool_calls=[_hold_call()]), AIMessage(content="Booked!")]
    )
    backend = StubBackend(now=NOW)
    graph = _graph(model, backend)
    config = _config("u1:unclear-flow")

    await _say(graph, config, "book me a Men's Haircut with Geoffrey at 3pm")

    for hesitation in ("what time was that again?", "hmm let me think"):
        paused = await graph.ainvoke(Command(resume=hesitation), config=config)
        assert "__interrupt__" in paused, "the user must still have a live way to answer"
        assert await backend.my_bookings(USER) == []
        assert len(backend._holds) == 1, "the hold must survive an unclear answer"

    await graph.ainvoke(Command(resume="yes"), config=config)
    bookings = await backend.my_bookings(USER)
    assert len(bookings) == 1
    assert backend._holds == {}


async def test_unclear_answer_triggers_one_converse_valid_side_call_with_the_users_question() -> (
    None
):
    """An UNCLEAR answer makes exactly one extra (side) model call before re-interrupting.

    The side call's input is the durable history plus a synthetic ToolMessage answering the held
    call — Converse-valid by construction, and validated for free since it flows through the same
    ``BedrockContractModel``. Assert the user's verbatim question reaches that call's last message.
    """
    model = BedrockContractModel(
        [
            AIMessage(content="", tool_calls=[_hold_call()]),
            AIMessage(content="It's $45."),
            AIMessage(content="Booked!"),
        ]
    )
    backend = StubBackend(now=NOW)
    graph = _graph(model, backend)
    config = _config("u1:side-call-flow")

    await _say(graph, config, "book me a haircut with Geoffrey at 3pm")
    calls_before = len(model.histories)

    await graph.ainvoke(Command(resume="how much is it again?"), config=config)

    assert len(model.histories) == calls_before + 1, "exactly one side call for one UNCLEAR answer"
    side_call_history = model.histories[-1]
    last_message = side_call_history[-1]
    assert isinstance(last_message, ToolMessage)
    assert "how much is it again?" in str(last_message.content)


async def test_side_call_reply_surfaces_in_the_interrupt_and_a_later_yes_still_commits() -> None:
    """The side call's reply text appears as ``assistant_reply``; the hold survives; yes commits."""
    model = BedrockContractModel(
        [
            AIMessage(content="", tool_calls=[_hold_call()]),
            AIMessage(content="It's $45."),
            AIMessage(content="Booked!"),
        ]
    )
    backend = StubBackend(now=NOW)
    graph = _graph(model, backend)
    config = _config("u1:side-reply-flow")

    await _say(graph, config, "book me a haircut with Geoffrey at 3pm")
    resumed = await graph.ainvoke(Command(resume="how much is it again?"), config=config)

    assert "__interrupt__" in resumed, "the hold must still be open"
    payload = resumed["__interrupt__"][0].value
    assert payload["assistant_reply"] == "It's $45."
    assert await backend.my_bookings(USER) == [], "nothing may book while the hold is still open"

    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    bookings = await backend.my_bookings(USER)
    assert len(bookings) == 1
    assert bookings[0].status is BookingStatus.CONFIRMED


async def test_fourth_unclear_answer_releases_the_hold_and_leaves_the_thread_usable() -> None:
    """After 3 UNCLEAR answers, the 4th stops the loop: hold released, nothing booked, no live
    interrupt, the held tool_call_id answered exactly once, and the thread stays usable afterward.
    """
    model = BedrockContractModel(
        [
            AIMessage(content="", tool_calls=[_hold_call()]),
            AIMessage(content="It's $45."),
            AIMessage(content="Still not sure? Let me know."),
            AIMessage(content="One more time — yes or no?"),
            AIMessage(content="Okay, no worries."),
            AIMessage(content="", tool_calls=[_read_call("call_read_2")]),
            AIMessage(content="Here are some salons."),
        ]
    )
    backend = StubBackend(now=NOW)
    graph = _graph(model, backend)
    config = _config("u1:cap-flow")

    await _say(graph, config, "book me a haircut with Geoffrey at 3pm")

    for hesitation in ("how much is it?", "hmm", "still thinking"):
        paused = await graph.ainvoke(Command(resume=hesitation), config=config)
        assert "__interrupt__" in paused, "the hold must still be open through the first 3 tries"
        assert backend._holds, "the hold must survive each unclear answer"

    final = await graph.ainvoke(Command(resume="I don't know, maybe"), config=config)

    assert "__interrupt__" not in final, "the 4th unclear answer must not leave a live interrupt"
    assert backend._holds == {}, "the hold must be released, not left to expire"
    assert await backend.my_bookings(USER) == [], "nothing may be booked"

    tool_call_ids = [m.tool_call_id for m in final["messages"] if isinstance(m, ToolMessage)]
    assert Counter(tool_call_ids)["call_hold_1"] == 1, "the held call must be answered exactly once"

    # The thread stays usable: a following read-only turn works and does not re-fire the gate.
    follow_up = await _say(graph, config, "find me a salon instead")
    assert "__interrupt__" not in follow_up, "a read-only turn must not re-fire the released gate"


async def test_side_call_failure_falls_back_and_a_later_yes_still_commits() -> None:
    """If the side model call raises, the loop still re-interrupts with a static fallback."""

    class FlakyModel:
        """Behaves like ``BedrockContractModel`` but raises on exactly one designated call."""

        def __init__(self, responses: list[AIMessage], raise_on_call: int) -> None:
            self._inner = BedrockContractModel(responses)
            self._raise_on_call = raise_on_call
            self._n = 0

        @property
        def histories(self) -> list[list[BaseMessage]]:
            return self._inner.histories

        async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
            self._n += 1
            if self._n == self._raise_on_call:
                # Still record/validate the attempted call for the assertions below, then raise —
                # mirrors a transient Bedrock failure on the side call specifically.
                body = [m for m in list(messages) if not isinstance(m, SystemMessage)]
                self._inner.histories.append(body)
                assert_converse_valid(body, where=f"model call #{len(self._inner.histories)}")
                raise RuntimeError("simulated Bedrock failure on the side call")
            return await self._inner.ainvoke(messages, config, **kwargs)

    # Call #1: the hold. Call #2: the side reply — this one raises. Call #3: agent after commit.
    model = FlakyModel(
        [AIMessage(content="", tool_calls=[_hold_call()]), AIMessage(content="Booked!")],
        raise_on_call=2,
    )
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    config = _config("u1:flaky-side-call")

    await _say(graph, config, "book me a haircut with Geoffrey at 3pm")
    resumed = await graph.ainvoke(Command(resume="how much is it again?"), config=config)

    assert "__interrupt__" in resumed, "a broken side call must not break the confirm loop"
    payload = resumed["__interrupt__"][0].value
    assert payload["assistant_reply"] == "Please answer yes or no to continue."
    assert await backend.my_bookings(USER) == []

    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    bookings = await backend.my_bookings(USER)
    assert len(bookings) == 1
    assert bookings[0].status is BookingStatus.CONFIRMED


async def test_mixed_batch_then_yes_produces_a_bedrock_valid_history() -> None:
    """A read + two writes in one model turn, then a yes: every call answered exactly once."""
    model = BedrockContractModel(
        [
            AIMessage(content="", tool_calls=[_read_call(), _hold_call(), _hold_call("c_hold_2")]),
            AIMessage(content="Booked!"),
        ]
    )
    backend = StubBackend(now=NOW)
    graph = _graph(model, backend)
    config = _config("u1:batch-flow")

    paused = await _say(graph, config, "find and book a Men's Haircut with Geoffrey at 3pm")
    assert "__interrupt__" in paused
    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)

    assert len(await backend.my_bookings(USER)) == 1, "only the confirmed proposal may commit"


async def test_refused_hold_hands_recovery_to_the_model_without_pausing() -> None:
    """A hold the capability refuses (ownership check) is an answer, not a confirmation."""
    cancel_unknown = {
        "name": "hold_cancel_booking",
        "args": {"booking_ref": "SQ_9999"},
        "id": "call_cancel_1",
        "type": "tool_call",
    }
    model = BedrockContractModel(
        [
            AIMessage(content="", tool_calls=[cancel_unknown]),
            AIMessage(content="I couldn't find that booking."),
        ]
    )
    backend = StubBackend(now=NOW)
    graph = _graph(model, backend)

    result = await _say(graph, _config("u1:refusal-flow"), "cancel SQ_9999")

    assert "__interrupt__" not in result, "nothing was held, so nothing must pause"
    recovery = model.histories[-1][-1]
    assert isinstance(recovery, ToolMessage)
    assert "not one of this user's bookings" in str(recovery.content)


async def test_expired_hold_on_yes_recovers_and_the_thread_stays_usable() -> None:
    """The user says yes after the hold's TTL: no booking, no crash, and the NEXT turn works.

    The follow-up turn is the load-bearing assertion: a stale ``pending_confirmation`` would
    re-fire the dead hold's interrupt on a later read-only turn.
    """
    model = BedrockContractModel(
        [
            AIMessage(content="", tool_calls=[_hold_call()]),
            AIMessage(content="That hold expired — want me to try again?"),
            AIMessage(content="", tool_calls=[_read_call()]),
            AIMessage(content="Here are some salons."),
        ]
    )
    backend = StubBackend(now=NOW, hold_ttl_seconds=0)
    graph = _graph(model, backend)
    config = _config("u1:expiry-flow")

    await _say(graph, config, "book me a Men's Haircut with Geoffrey at 3pm")
    resumed = await graph.ainvoke(Command(resume={"confirmed": True}), config=config)

    assert "__interrupt__" not in resumed
    assert await backend.my_bookings(USER) == [], "an expired hold must never commit"

    follow_up = await _say(graph, config, "ok, find me a salon instead")
    assert "__interrupt__" not in follow_up, (
        "a read-only turn after a failed confirm must not re-fire the dead hold's gate"
    )


async def test_multi_turn_conversation_history_stays_bedrock_valid_throughout() -> None:
    """A realistic demo session: browse, book (yes), cancel attempt (no), chat — one thread.

    Every model call across all four turns sees a Bedrock-valid history; exactly one booking
    exists at the end. This is the whole-session guarantee a live demo actually depends on.
    """
    model = BedrockContractModel(
        [
            AIMessage(content="", tool_calls=[_read_call()]),
            AIMessage(content="Two salons found."),
            AIMessage(content="", tool_calls=[_hold_call("call_hold_a")]),
            AIMessage(content="Booked!"),
            AIMessage(content="", tool_calls=[_hold_call("call_hold_b")]),
            AIMessage(content="Okay, I won't."),
            AIMessage(content="You're welcome!"),
        ]
    )
    backend = StubBackend(now=NOW)
    graph = _graph(model, backend)
    config = _config("u1:session-flow")

    await _say(graph, config, "find me a salon")
    await _say(graph, config, "book the Men's Haircut at 3pm with Geoffrey")
    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    await _say(graph, config, "actually book another one")
    await graph.ainvoke(Command(resume={"confirmed": False}), config=config)
    await _say(graph, config, "thanks")

    assert len(await backend.my_bookings(USER)) == 1
    assert backend._holds == {}
    assert len(model.histories) == 7, "every scripted turn must actually reach the model"


# --------------------------------------------------------------------------------------
# API scenarios: the same guarantees over real HTTP + SSE, as the demo client sees them.
# --------------------------------------------------------------------------------------


def _jwt(sub: str = "u1") -> str:
    def b64(d: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': sub})}.sig"


def _api(
    responses: list[AIMessage], backend: StubBackend | None = None
) -> tuple[TestClient, StubBackend, BedrockContractModel]:
    backend = backend or StubBackend(now=NOW)
    model = BedrockContractModel(responses)
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    return TestClient(create_app(graph=graph)), backend, model


def _events(client: TestClient, body: dict) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    headers = {"Authorization": f"Bearer {_jwt()}"}
    body = {"a2ui_capabilities": CAPS, **body}  # an app that draws cards (concierge-agent-ui)
    with client.stream("POST", "/v1/chat", headers=headers, json=body) as resp:
        assert resp.status_code == 200
        event = None
        for line in resp.iter_lines():
            if not line:
                continue
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event:
                out.append((event, json.loads(line.split(":", 1)[1].strip())))
                event = None
    return out


async def test_stale_confirm_tap_is_a_graceful_noop_and_never_double_books() -> None:
    """INV-006 at the API edge: a duplicate/late confirm tap after the gate resolved is a no-op.

    Strictly: no ``error`` event (an error here would flash a failure at the user right after a
    successful booking), the turn still terminates with ``done``, and the booking count is
    unchanged.
    """
    client, backend, _ = _api(
        [AIMessage(content="", tool_calls=[_hold_call()]), AIMessage(content="Booked!")]
    )

    asked = _events(
        client, {"session_id": "s-stale", "message": "book a Men's Haircut with Geoffrey at 3pm"}
    )
    hold = next(d for e, d in asked if e == "confirm")["hold_id"]
    _events(client, {"session_id": "s-stale", "a2ui_action": book(hold)})
    assert len(await backend.my_bookings(USER)) == 1

    stale = _events(client, {"session_id": "s-stale", "a2ui_action": book(hold)})

    kinds = [e for e, _ in stale]
    assert "error" not in kinds, f"a stale tap must be a no-op, not an error: {stale}"
    assert kinds[-1] == "done"
    assert len(await backend.my_bookings(USER)) == 1, "a stale tap must never double-book"


async def test_unclear_text_over_http_keeps_the_confirm_answerable_then_commits() -> None:
    """The demo's riskiest live moment: the user hesitates instead of tapping yes/no.

    The reply must re-surface a ``confirm`` event (the client still has something to answer),
    nothing may book yet, and a subsequent typed "yes" must commit exactly one booking.
    """
    client, backend, _ = _api(
        [AIMessage(content="", tool_calls=[_hold_call()]), AIMessage(content="Booked!")]
    )

    _events(
        client, {"session_id": "s-hesitate", "message": "book a Men's Haircut with Geoffrey at 3pm"}
    )
    hesitate = _events(client, {"session_id": "s-hesitate", "message": "how much is it again?"})

    kinds = [e for e, _ in hesitate]
    assert "confirm" in kinds, "after an unclear answer the client must still be able to answer"
    assert "error" not in kinds
    assert await backend.my_bookings(USER) == []
    # The user's words must not vanish: the re-issued confirm card echoes what they said, so the
    # client can render the still-open question alongside the pending action.
    confirm_payload = next(d for e, d in hesitate if e == "confirm")
    assert "how much is it again?" in confirm_payload.get("clarification_needed", ""), (
        f"the user's unclear words were discarded: {confirm_payload}"
    )

    resumed = _events(client, {"session_id": "s-hesitate", "message": "yes"})
    actions = [d for e, d in resumed if e == "action"]
    assert "BookingSummary" in card_kinds(actions), f"yes did not commit: {resumed}"
    assert len(await backend.my_bookings(USER)) == 1


async def test_expired_hold_over_http_degrades_into_a_normal_turn() -> None:
    """Confirming after TTL expiry: no booking, no error event, and the model explains."""
    client, backend, _ = _api(
        [
            AIMessage(content="", tool_calls=[_hold_call()]),
            AIMessage(content="That hold expired — want me to try again?"),
        ],
        backend=StubBackend(now=NOW, hold_ttl_seconds=0),
    )

    asked = _events(
        client, {"session_id": "s-expired", "message": "book a Men's Haircut with Geoffrey at 3pm"}
    )
    hold = next(d for e, d in asked if e == "confirm")["hold_id"]
    resumed = _events(client, {"session_id": "s-expired", "a2ui_action": book(hold)})

    kinds = [e for e, _ in resumed]
    assert "error" not in kinds, f"an expired hold is a recoverable refusal, not a crash: {resumed}"
    assert kinds[-1] == "done"
    assert "confirm" not in kinds, "the dead hold's gate must not re-fire"
    assert await backend.my_bookings(USER) == []
