"""A tool call whose arguments are not valid JSON is answered, never left open.

When a model's arguments to a call do not parse, langchain puts that call in
``AIMessage.invalid_tool_calls``, not ``.tool_calls``. Nothing read that list, but the provider
clients send it back as the assistant's tool calls (``langchain_openai``'s
``_convert_message_to_dict`` merges both lists; Bedrock keeps the ``toolUse`` block in the content),
so the next model call was refused: "An assistant message with 'tool_calls' must be followed by tool
messages responding to each 'tool_call_id'". When every call in a step was malformed, ``route``
ended the turn, and every later turn on the thread failed the same way.

Driven through the real graph (``build_graph(..., model_factory=...)``) against the stub backend,
with a scripted model that records what it was shown. Each model input is checked the way the
OpenAI-compatible API checks it: serialised with ``_convert_message_to_dict``, exactly what goes on
the wire. Nothing reaches a network.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_openai.chat_models.base import _convert_message_to_dict
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import build_graph
from concierge.config import get_settings
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._caller_picked import caller_picked
from .test_gate import HOLD_CALL
from .test_model_decides import _call, _gate, _pending, _propose_move, _said, _verdict

USER = Principal(user_id="u1")
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)

READ = {"name": "my_bookings", "args": {}, "id": "call_read", "type": "tool_call"}


def _bad(call_id: str = "call_bad", name: str = "list_categories") -> dict[str, Any]:
    """A call whose arguments did not parse, as langchain records it."""
    return {
        "type": "invalid_tool_call",
        "name": name,
        "args": '{"query": "Sharp and Co", ',
        "id": call_id,
        "error": None,
    }


class RecordingModel:
    """Scripted replies; records every message list it was handed."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.seen: list[list[BaseMessage]] = []

    @property
    def calls(self) -> int:
        return len(self.seen)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.seen.append(list(messages))
        return self._responses.pop(0) if self._responses else AIMessage(content="Anything else?")


def _graph(model: RecordingModel) -> tuple[Any, StubBackend]:
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, s: model)
    return graph, backend


def _config(thread: str) -> dict:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}


def _wire_problems(messages: Sequence[BaseMessage]) -> list[str]:
    """What the OpenAI-compatible API would refuse in ``messages``: an assistant tool call with no
    tool message after it, a tool message answering no call, or a call answered twice."""
    wire = [_convert_message_to_dict(m) for m in messages]
    problems: list[str] = []
    i = 0
    while i < len(wire):
        msg = wire[i]
        if msg["role"] == "tool":
            problems.append(f"tool message at {i} answers no call: {msg['tool_call_id']}")
            i += 1
            continue
        if msg["role"] == "assistant" and msg.get("tool_calls"):
            need = [tc["id"] for tc in msg["tool_calls"]]
            got: list[str] = []
            j = i + 1
            while j < len(wire) and wire[j]["role"] == "tool":
                got.append(wire[j]["tool_call_id"])
                j += 1
            problems += [f"unanswered {n} at {i}" for n in need if n not in got]
            problems += [f"answers no call {g} at {i}" for g in got if g not in need]
            problems += [f"answered twice {g} at {i}" for g in set(got) if got.count(g) > 1]
            i = j
            continue
        i += 1
    return problems


def _call_ids(messages: Sequence[BaseMessage]) -> list[str]:
    """Every call id the assistant made, parsed or not."""
    return [
        str(call["id"])
        for m in messages
        if isinstance(m, AIMessage)
        for call in [*m.tool_calls, *m.invalid_tool_calls]
    ]


def _answers(messages: Sequence[BaseMessage]) -> dict[str, list[ToolMessage]]:
    out: dict[str, list[ToolMessage]] = {}
    for m in messages:
        if isinstance(m, ToolMessage):
            out.setdefault(m.tool_call_id, []).append(m)
    return out


def _assert_bad_answered(answer: ToolMessage, name: str = "list_categories") -> None:
    assert answer.status == "error"
    assert "not valid JSON" in str(answer.content)
    assert name in str(answer.content)
    assert "Nothing was done" in str(answer.content)


# --- (a) one malformed call in a parallel batch -------------------------------------------------


async def test_a_malformed_call_beside_a_valid_read_is_answered_by_the_gate() -> None:
    model = RecordingModel(
        [
            AIMessage(content="", tool_calls=[READ], invalid_tool_calls=[_bad()]),
            AIMessage(content="You have nothing booked."),
        ]
    )
    graph, _ = _graph(model)

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="what have I got booked?")]}, config=_config("u1:a")
    )

    assert model.calls == 2
    assert _wire_problems(model.seen[1]) == []
    messages = result["messages"]
    answers = _answers(messages)
    # The gate answered it in the checkpoint, not only the model-side mend.
    assert {i: len(a) for i, a in answers.items()} == {"call_read": 1, "call_bad": 1}
    _assert_bad_answered(answers["call_bad"][0])
    assert answers["call_read"][0].status != "error"
    assert messages[-1].content == "You have nothing booked."


# --- (b) every call in the step malformed --------------------------------------------------------


async def test_a_step_of_only_malformed_calls_is_answered_and_the_turn_goes_on() -> None:
    model = RecordingModel(
        [
            AIMessage(
                content="",
                invalid_tool_calls=[_bad("call_bad_1"), _bad("call_bad_2", "my_bookings")],
            ),
            AIMessage(content="Sorry, let me try that again. What are you after?"),
        ]
    )
    graph, _ = _graph(model)
    config = _config("u1:b")

    result = await graph.ainvoke({"messages": [HumanMessage(content="haircut?")]}, config=config)

    assert model.calls == 2, "the malformed step goes to the gate, then back to the model"
    assert _wire_problems(model.seen[1]) == []
    answers = _answers(result["messages"])
    assert {i: len(a) for i, a in answers.items()} == {"call_bad_1": 1, "call_bad_2": 1}
    _assert_bad_answered(answers["call_bad_1"][0])
    _assert_bad_answered(answers["call_bad_2"][0], "my_bookings")
    assert result["messages"][-1].content.startswith("Sorry, let me try")

    # The thread is not broken: the next turn reaches the model with a valid history.
    await graph.ainvoke({"messages": [HumanMessage(content="a haircut")]}, config=config)
    assert model.calls == 3
    assert _wire_problems(model.seen[2]) == []


# --- (c) a malformed call beside a held write ----------------------------------------------------


async def test_a_malformed_call_beside_a_hold_leaves_the_hold_to_confirm() -> None:
    model = RecordingModel(
        [
            AIMessage(content="", tool_calls=[HOLD_CALL], invalid_tool_calls=[_bad()]),
            AIMessage(content="Booked."),
        ]
    )
    graph, backend = _graph(model)
    config = _config("u1:c")

    first = await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )

    assert "__interrupt__" in first, "the hold is still held for the caller's yes"
    state = await graph.aget_state(config)
    assert state.values["pending_confirmation"]["tool_call_id"] == HOLD_CALL["id"]
    answers = _answers(state.values["messages"])
    assert {i: len(a) for i, a in answers.items()} == {"call_bad": 1}, (
        "the gate answers the malformed call and leaves the held write's id to confirm"
    )
    _assert_bad_answered(answers["call_bad"][0])
    assert model.calls == 1

    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)

    assert len(await backend.my_bookings(USER)) == 1
    assert model.calls == 2
    assert _wire_problems(model.seen[1]) == []
    messages = (await graph.aget_state(config)).values["messages"]
    answers = _answers(messages)
    assert {i: len(a) for i, a in answers.items()} == {"call_bad": 1, HOLD_CALL["id"]: 1}
    assert sorted(_call_ids(messages)) == sorted(answers)


# --- (d) a thread that is already stuck recovers -------------------------------------------------


@pytest.mark.parametrize(
    "stuck",
    [
        pytest.param(
            [
                AIMessage(content="", tool_calls=[READ], invalid_tool_calls=[_bad()]),
                ToolMessage(content="[]", tool_call_id="call_read"),
                AIMessage(content="You have nothing booked."),
            ],
            id="beside-a-valid-call",
        ),
        pytest.param(
            [AIMessage(content="", invalid_tool_calls=[_bad()])],
            id="the-turn-ended-on-it",
        ),
    ],
)
async def test_a_thread_left_with_an_unanswered_malformed_call_recovers(
    stuck: list[BaseMessage],
) -> None:
    model = RecordingModel([AIMessage(content="Yes, I'm here.")])
    graph, _ = _graph(model)

    result = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(content="what have I got booked?"),
                *stuck,
                HumanMessage(content="are you there?"),
            ]
        },
        config=_config("u1:d"),
    )

    assert model.calls == 1
    assert _wire_problems(model.seen[0]) == []
    assert result["messages"][-1].content == "Yes, I'm here."


# --- A question at an open hold, answered with reads (model_decides) -----------------------------


@pytest.fixture
def model_decides(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("CONCIERGE_MODEL_DECIDES", "true")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


async def test_a_malformed_call_in_a_hold_question_is_answered(model_decides: None) -> None:
    _, roles, graph, config, hold_id = await _propose_move("u1:md-invalid")
    roles.judge.append(_verdict(hold_id, "question", "is my Friday one still on"))
    roles.question += [
        AIMessage(
            content="",
            tool_calls=[_call("my_bookings", {}, "c_q_list")],
            invalid_tool_calls=[_bad("c_q_bad")],
        ),
        AIMessage(content="Your haircut is still on. Shall I move it, yes or no?"),
    ]

    await graph.ainvoke(Command(resume=_said("Hang on, is my Friday one still on?")), config=config)

    assert roles.calls["question"] == 2
    assert _wire_problems(roles.seen["question"][1]) == []
    gate = await _gate(graph, config)
    assert gate["assistant_reply"].startswith("Your haircut is still on")
    pending = await _pending(graph, config)
    assert pending is not None and pending["hold_id"] == hold_id
