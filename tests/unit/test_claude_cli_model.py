"""The brain's 'claude_cli' model provider: Claude through the local Claude Code CLI.

Local eval/dev only. No test here runs a CLI or reaches the network: the subprocess seam
(``claude_cli_model.run_cli``) is replaced by a scripted runner that answers as the CLI's
``--output-format json`` does. The graph tests drive the REAL assembly (``build_graph`` with the
production ``build_model``), so the provider is reached exactly as an eval run reaches it.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge import claude_cli as shared_cli
from concierge.brain import claude_cli_model as cli_module
from concierge.brain import model as model_module
from concierge.brain.claude_cli_model import (
    ChatClaudeCli,
    MalformedReply,
    build_prompts,
    parse_reply,
    serialise,
)
from concierge.brain.graph import build_graph
from concierge.brain.model import ModelConfigError, build_model, model_id_for
from concierge.claude_cli import CliCallError
from concierge.config import MODALITY_CONFIG_KEY, ModelTier, Settings, get_settings
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

USER = Principal(user_id="u1")

#: Every wait between CLI tries the code under test asked for, in seconds.
waits: list[float] = []


async def _no_wait(seconds: float) -> None:
    waits.append(seconds)


NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 17, 15, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    # No test waits between tries, and every failed call's raw output lands in this test's dir.
    waits.clear()
    monkeypatch.setattr(shared_cli, "_sleep", _no_wait)
    monkeypatch.setattr(shared_cli, "DEFAULT_DEBUG_DIR", tmp_path / "cli-debug")
    for name in (
        "CONCIERGE_MODEL_PROVIDER_FAST",
        "CONCIERGE_MODEL_PROVIDER_DEEP",
        "CONCIERGE_BEDROCK_ENDPOINT",
        "CONCIERGE_ENV",
    ):
        monkeypatch.delenv(name, raising=False)

    def clear() -> None:
        get_settings.cache_clear()
        model_module._BOUND.clear()
        model_module._claude_cli_chat_model.cache_clear()
        model_module._openai_chat_model.cache_clear()
        cli_module._SEMAPHORES.clear()

    clear()
    yield
    clear()


def _cli_result(answer: dict[str, Any] | None, *, text: str = "", **extra: Any) -> str:
    """What ``claude -p --output-format json`` prints for one answer."""
    result: dict[str, Any] = {
        "type": "result",
        "is_error": False,
        "result": text or (json.dumps(answer) if answer is not None else ""),
        "usage": {
            "input_tokens": 3,
            "cache_creation_input_tokens": 100,
            "cache_read_input_tokens": 1000,
            "output_tokens": 40,
        },
        "modelUsage": {"claude-sonnet-test": {"inputTokens": 3}},
    }
    if answer is not None:
        result["structured_output"] = answer
    result.update(extra)
    return json.dumps(result)


class ScriptedCli:
    """A runner that answers each call with the next scripted stdout and records what it got."""

    def __init__(self, outputs: list[str]) -> None:
        self._outputs = list(outputs)
        self.calls: list[tuple[list[str], str]] = []

    async def __call__(
        self, argv: list[str], stdin: str, cwd: str, limit: float
    ) -> tuple[int, str, str]:
        self.calls.append((argv, stdin))
        if not self._outputs:
            return 0, _cli_result({"text": "Anything else?", "tool_calls": []}), ""
        return 0, self._outputs.pop(0), ""


def _system_prompt(argv: list[str]) -> str:
    return argv[argv.index("--system-prompt") + 1]


# --- serialisation ----------------------------------------------------------------------------


def test_serialise_keeps_roles_tool_calls_and_tool_results_in_order() -> None:
    messages = [
        SystemMessage(content=[{"type": "text", "text": "Be brief."}, {"cachePoint": {}}]),
        HumanMessage(content="what have I booked?"),
        AIMessage(
            content="Checking.",
            tool_calls=[{"name": "my_bookings", "args": {"when": "upcoming"}, "id": "c1"}],
        ),
        ToolMessage(content="no bookings", tool_call_id="c1"),
        SystemMessage(content="Turn context: it is Friday."),
        AIMessage(content="You have none."),
    ]

    system, transcript = serialise(messages)

    assert system == "Be brief.", "text blocks joined, the cache point dropped"
    order = [
        "<caller>\nwhat have I booked?",
        '<tool_calls>[{"id": "c1", "name": "my_bookings", "args": {"when": "upcoming"}}]',
        '<tool_result tool="my_bookings" call_id="c1">\nno bookings',
        "<system_note>\nTurn context: it is Friday.",
        "<assistant>\nYou have none.",
    ]
    positions = [transcript.index(part) for part in order]
    assert positions == sorted(positions)


def test_tools_and_protocol_follow_the_system_prompt() -> None:
    spec = {
        "name": "my_bookings",
        "description": "List bookings.",
        "parameters": {"type": "object"},
    }

    system, stdin = build_prompts([SystemMessage(content="Concierge."), HumanMessage("hi")], [spec])

    assert system.startswith("Concierge.")
    assert "machine protocol" in system and '"name": "my_bookings"' in system
    assert "<caller>\nhi" in stdin


def test_a_system_prompt_too_long_for_argv_rides_stdin() -> None:
    huge = "x" * (cli_module._ARGV_SYSTEM_PROMPT_MAX_BYTES + 1)

    system, stdin = build_prompts([SystemMessage(content=huge), HumanMessage("hi")], [])

    assert system == cli_module.PROTOCOL
    assert huge in stdin and "<caller>\nhi" in stdin


def test_stdin_footer_asks_for_structured_output_tool_not_plain_text_json() -> None:
    _, stdin = build_prompts([HumanMessage("hi")], [])
    footer = stdin.rsplit("\n\n", 1)[-1]

    assert "StructuredOutput" in footer
    assert "do not write JSON as plain text" in footer
    assert "Now write the assistant's next turn" not in footer


# --- parsing ----------------------------------------------------------------------------------


def test_parse_reads_parallel_calls_with_fresh_unique_ids() -> None:
    text, calls = parse_reply(
        {
            "text": "",
            "tool_calls": [
                {"name": "a", "args": {"x": 1}},
                {"name": "b", "args": '{"y": 2}'},
            ],
        },
        ["a", "b"],
    )

    assert text == ""
    assert [(c["name"], c["args"]) for c in calls] == [("a", {"x": 1}), ("b", {"y": 2})]
    ids = [c["id"] for c in calls]
    assert len(set(ids)) == 2 and all(i.startswith("call_") for i in ids)


def test_parse_reads_an_object_out_of_fenced_text() -> None:
    text, calls = parse_reply('```json\n{"text": "Hi there", "tool_calls": []}\n```', ["a"])
    assert (text, calls) == ("Hi there", [])


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"text": "", "tool_calls": [{"name": "nope", "args": {}}]}, "not a tool"),
        ({"text": "", "tool_calls": [{"name": "a", "args": [1]}]}, "not a JSON object"),
        ({"text": "", "tool_calls": []}, "empty"),
        ("not json at all", "not a JSON object"),
        ({"text": 3, "tool_calls": []}, "not a string"),
    ],
)
def test_parse_rejects_a_malformed_answer(raw: Any, error: str) -> None:
    with pytest.raises(MalformedReply, match=error):
        parse_reply(raw, ["a"])


# --- the model on a scripted CLI --------------------------------------------------------------


async def test_a_tool_call_answer_becomes_an_ai_message_with_tool_calls_and_usage() -> None:
    cli = ScriptedCli(
        [_cli_result({"text": "", "tool_calls": [{"name": "my_bookings", "args": {}}]})]
    )
    spec = {
        "type": "function",
        "function": {"name": "my_bookings", "description": "d", "parameters": {"type": "object"}},
    }
    model = ChatClaudeCli(model="sonnet", cli="claude", runner=cli).bind_tools([spec])

    reply = await model.ainvoke([SystemMessage(content="Concierge."), HumanMessage("bookings?")])

    assert isinstance(reply, AIMessage)
    assert [c["name"] for c in reply.tool_calls] == ["my_bookings"]
    assert reply.usage_metadata is not None
    assert reply.usage_metadata["input_tokens"] == 1103
    assert reply.usage_metadata["output_tokens"] == 40
    assert reply.usage_metadata.get("input_token_details", {}).get("cache_read") == 1000
    assert reply.response_metadata["model_name"] == "claude-sonnet-test"
    argv, stdin = cli.calls[0]
    for flag in ("-p", "--no-session-persistence", "--strict-mcp-config", "--json-schema"):
        assert flag in argv
    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--model") + 1] == "sonnet"
    schema = json.loads(argv[argv.index("--json-schema") + 1])
    assert schema["properties"]["tool_calls"]["items"]["properties"]["name"]["enum"] == [
        "my_bookings"
    ]
    assert "<caller>\nbookings?" in stdin


async def test_a_malformed_answer_is_retried_once_with_the_error() -> None:
    cli = ScriptedCli(
        [
            _cli_result({"text": "", "tool_calls": [{"name": "book_it_now", "args": {}}]}),
            _cli_result({"text": "Here you go.", "tool_calls": []}),
        ]
    )
    model = ChatClaudeCli(runner=cli).bind_tools(
        [{"type": "function", "function": {"name": "a", "parameters": {"type": "object"}}}]
    )

    reply = await model.ainvoke([HumanMessage("hi")])

    assert reply.content == "Here you go."
    assert len(cli.calls) == 2
    assert "could not be used" in cli.calls[1][1] and "book_it_now" in cli.calls[1][1]
    assert reply.response_metadata["claude_cli_attempts"] == 2
    assert reply.usage_metadata is not None
    assert reply.usage_metadata["output_tokens"] == 80, "both attempts are counted"


async def test_two_malformed_answers_raise_never_a_fallback_reply() -> None:
    """FX-01: words the model did not give as its answer never reach the caller as a reply."""
    cli = ScriptedCli(
        [_cli_result(None, text="I think you want a haircut."), _cli_result(None, text="Sorry!")]
    )

    with pytest.raises(MalformedReply, match="two malformed answers"):
        await ChatClaudeCli(runner=cli).ainvoke([HumanMessage("hi")])
    assert len(cli.calls) == 2


@pytest.mark.parametrize(
    ("code", "out", "error", "kind"),
    [
        (1, "", "claude exited 1", "exit"),
        (0, json.dumps({"is_error": True, "result": "usage limit"}), "usage limit", "rate_limit"),
    ],
)
async def test_a_failed_cli_run_is_retried_then_raises(
    code: int, out: str, error: str, kind: str
) -> None:
    tries = 0

    async def runner(argv: list[str], stdin: str, cwd: str, limit: float) -> tuple[int, str, str]:
        nonlocal tries
        tries += 1
        return code, out, "boom"

    with pytest.raises(CliCallError, match=error) as raised:
        await ChatClaudeCli(runner=runner).ainvoke([HumanMessage("hi")])
    assert tries == 3, "three tries, then an error: never a reply"
    assert raised.value.kind == kind
    assert raised.value.attempts == 3


async def test_a_timeout_is_passed_to_the_runner_retried_and_raises() -> None:
    seen: list[float] = []

    async def runner(argv: list[str], stdin: str, cwd: str, limit: float) -> tuple[int, str, str]:
        seen.append(limit)
        raise TimeoutError

    with pytest.raises(CliCallError, match="within 7.5s") as raised:
        await ChatClaudeCli(runner=runner, timeout_seconds=7.5).ainvoke([HumanMessage("hi")])
    assert seen == [7.5, 7.5, 7.5]
    assert raised.value.kind == "timeout"


async def test_no_more_clis_run_at_once_than_the_bound() -> None:
    running = 0
    peak = 0

    async def runner(argv: list[str], stdin: str, cwd: str, limit: float) -> tuple[int, str, str]:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        return 0, _cli_result({"text": "ok", "tool_calls": []}), ""

    model = ChatClaudeCli(runner=runner, max_concurrency=2)
    await asyncio.gather(*(model.ainvoke([HumanMessage(str(i))]) for i in range(8)))

    assert peak == 2


# --- FX-01: a CLI run that gave no answer is retried, recorded and never a reply ---------------

#: CR-01's turn 1 in golden round 5: no tool called, nothing failed, and the caller was told this.
OUTAGE = (
    "I can't check Sharp & Co's times right now, so I haven't booked anything. Want me to try "
    "again in a moment?"
)
SEARCH = {
    "type": "function",
    "function": {"name": "search_providers", "description": "d", "parameters": {"type": "object"}},
}


def _stream(*events: dict[str, Any]) -> str:
    """What ``--output-format stream-json --verbose`` prints: one JSON object per line."""
    return "\n".join(json.dumps(e) for e in events) + "\n"


def _schema_broken_then_capped() -> str:
    """The run the 2026-12-12 reproduction showed: the model's answer broke the schema, the CLI
    handed it an error, and with ``--max-turns 1`` the run ends there as an error."""
    return _stream(
        {"type": "system", "subtype": "init", "tools": ["StructuredOutput"]},
        {
            "type": "assistant",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "name": "StructuredOutput",
                        "input": {
                            "text": "",
                            "tool_calls": [{"name": "search_providers", "args": "Sharp"}],
                        },
                    }
                ]
            },
        },
        {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "is_error": True,
                        "content": "Output does not match required schema: /tool_calls/0/args",
                    }
                ]
            },
        },
        {
            "type": "result",
            "subtype": "error_max_turns",
            "is_error": True,
            "num_turns": 2,
            "stop_reason": "tool_use",
            "errors": ["Reached maximum number of turns (1)"],
        },
    )


def _native_calls_then_capped(*calls: tuple[str, dict[str, Any]], text: str = "") -> str:
    """CR-01's turn 1 as the CLI printed it on 2026-12-12 (three tries out of three): the model
    called the concierge's tools as its own, the CLI answered "No such tool available" as an
    error, the model called the next one, and ``--max-turns 1`` ended the run."""
    events: list[dict[str, Any]] = [
        {"type": "system", "subtype": "init", "tools": ["StructuredOutput"]}
    ]
    if text:
        events.append(
            {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}
        )
    first, *later = calls
    events.append(
        {
            "type": "assistant",
            "message": {"content": [{"type": "tool_use", "name": first[0], "input": first[1]}]},
        }
    )
    for name, args in later:
        events.append(
            {
                "type": "user",
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "is_error": True,
                            "content": "<tool_use_error>Error: No such tool available: "
                            f"{first[0]}</tool_use_error>",
                        }
                    ]
                },
            }
        )
        events.append(
            {
                "type": "assistant",
                "message": {"content": [{"type": "tool_use", "name": name, "input": args}]},
            }
        )
    events.append(
        {
            "type": "result",
            "subtype": "error_max_turns",
            "is_error": True,
            "num_turns": 2,
            "stop_reason": "tool_use",
            "errors": ["Reached maximum number of turns (1)"],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
    )
    return _stream(*events)


CURRENT_DATE = {
    "type": "function",
    "function": {"name": "current_date", "description": "d", "parameters": {"type": "object"}},
}


async def test_a_first_turn_of_native_tool_calls_is_the_models_tool_request() -> None:
    """FX-01's cause, caught in the raw output: the model called the tools natively. Its first
    turn, before it saw any error, is its request; what it called after the error is not."""
    cli = ScriptedCli(
        [
            _native_calls_then_capped(
                ("current_date", {}), ("search_providers", {"query": "Sharp & Co Barbers"})
            )
        ]
    )
    model = ChatClaudeCli(runner=cli).bind_tools([CURRENT_DATE, SEARCH])

    reply = await model.ainvoke([HumanMessage("Book me at Sharp & Co on Monday at 3pm")])

    assert len(cli.calls) == 1, "no retry: the request was read"
    assert [c["name"] for c in reply.tool_calls] == ["current_date"]
    assert reply.content == ""
    meta = reply.response_metadata
    assert meta["claude_cli_native_calls"] == 1
    assert meta["claude_cli_failures"] == []
    assert reply.usage_metadata is not None and reply.usage_metadata["output_tokens"] == 5


async def test_a_native_call_to_an_unbound_tool_is_a_malformed_answer() -> None:
    cli = ScriptedCli(
        [
            _native_calls_then_capped(("Bash", {"command": "ls"})),
            _cli_result({"text": "", "tool_calls": [{"name": "search_providers", "args": {}}]}),
        ]
    )

    reply = await ChatClaudeCli(runner=cli).bind_tools([SEARCH]).ainvoke([HumanMessage("hi")])

    assert [c["name"] for c in reply.tool_calls] == ["search_providers"]
    assert "'Bash', not a tool" in cli.calls[1][1]


async def test_native_calls_are_never_read_from_a_run_that_answered_in_structured_output() -> None:
    """A first turn through ``StructuredOutput`` that broke the schema is retried, not read."""
    cli = ScriptedCli(
        [
            _schema_broken_then_capped(),
            _cli_result({"text": "Hi.", "tool_calls": []}),
        ]
    )

    reply = await ChatClaudeCli(runner=cli).bind_tools([SEARCH]).ainvoke([HumanMessage("hi")])

    assert reply.content == "Hi."
    assert reply.response_metadata["claude_cli_native_calls"] == 0
    assert len(cli.calls) == 2


def _plain_text_then_capped(text: str, *, thinking: str = "") -> str:
    """Turn 1 emitted plain assistant text instead of calling ``StructuredOutput``; the CLI
    injected ``[structured-output-enforce]`` and capped at ``--max-turns 1``."""
    events: list[dict[str, Any]] = [
        {"type": "system", "subtype": "init", "tools": ["StructuredOutput"]}
    ]
    if thinking:
        events.append(
            {
                "type": "assistant",
                "message": {"content": [{"type": "thinking", "thinking": thinking}]},
            }
        )
    events.extend(
        [
            {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}},
            {
                "type": "user",
                "message": {
                    "content": [
                        {
                            "type": "text",
                            "text": "[structured-output-enforce] You MUST call the "
                            "StructuredOutput tool to complete this request. Call this tool now.",
                        }
                    ]
                },
            },
            {
                "type": "result",
                "subtype": "error_max_turns",
                "is_error": True,
                "num_turns": 2,
                "stop_reason": "end_turn",
                "errors": ["Reached maximum number of turns (1)"],
                "usage": {"input_tokens": 12, "output_tokens": 8},
            },
        ]
    )
    return _stream(*events)


def _double_encoded_structured_then_capped(inner_text: str) -> str:
    """Turn 1 called ``StructuredOutput`` with only ``"text"`` holding a JSON string; the CLI
    rejected the missing ``tool_calls`` key and capped at ``--max-turns 1``."""
    return _stream(
        {"type": "system", "subtype": "init", "tools": ["StructuredOutput"]},
        {
            "type": "assistant",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "name": "StructuredOutput",
                        "input": {"text": inner_text},
                    }
                ]
            },
        },
        {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "is_error": True,
                        "content": "Output does not match required schema: root: must have "
                        "required property 'tool_calls'",
                    }
                ]
            },
        },
        {
            "type": "result",
            "subtype": "error_max_turns",
            "is_error": True,
            "num_turns": 2,
            "stop_reason": "tool_use",
            "errors": ["Reached maximum number of turns (1)"],
            "usage": {"input_tokens": 15, "output_tokens": 9},
        },
    )


@pytest.mark.parametrize(
    "raw_text",
    [
        json.dumps({"text": "Marcus has Monday at three. Want it?", "tool_calls": []}),
        "```json\n"
        + json.dumps({"text": "Marcus has Monday at three. Want it?", "tool_calls": []})
        + "\n```",
    ],
)
async def test_first_turn_plain_text_json_is_rescued_on_error_max_turns(raw_text: str) -> None:
    """R6 §4 (_shorter / _hold_question_reply / main agent): plain-text JSON (bare or fenced)
    followed by ``[structured-output-enforce]`` -> ``error_max_turns`` is rescued on attempt 1."""
    cli = ScriptedCli([_plain_text_then_capped(raw_text)])

    reply = await ChatClaudeCli(runner=cli).ainvoke([HumanMessage("hi")])

    assert len(cli.calls) == 1
    assert reply.content == "Marcus has Monday at three. Want it?"
    assert reply.tool_calls == []
    assert reply.response_metadata["claude_cli_failures"] == []
    assert reply.usage_metadata is not None and reply.usage_metadata["output_tokens"] == 8


async def test_first_turn_plain_text_empty_json_hands_off_to_malformed_retry() -> None:
    """R6 §4 (WL-04): plain-text ``{"text":"","tool_calls":[]}`` is rescued so ``parse_reply``
    raises ``MalformedReply`` and asks again once, instead of failing 3x on ``error_max_turns``."""
    cli = ScriptedCli(
        [
            _plain_text_then_capped('{"text": "", "tool_calls": []}'),
            _cli_result({"text": "Saturday at Sharp and Co.?", "tool_calls": []}),
        ]
    )

    reply = await ChatClaudeCli(runner=cli).ainvoke([HumanMessage("hi")])

    assert len(cli.calls) == 2
    assert reply.content == "Saturday at Sharp and Co.?"
    assert reply.response_metadata["claude_cli_malformed"] == 1
    assert reply.response_metadata["claude_cli_failures"] == []
    assert 'both "text" and "tool_calls" are empty' in cli.calls[1][1]


async def test_double_encoded_structured_output_is_rescued_on_error_max_turns() -> None:
    """R6 §4 (main agent schema error): ``StructuredOutput({"text": "<json>"})`` is unwrapped and
    validated by ``parse_reply`` on attempt 1."""
    inner = json.dumps(
        {"text": "", "tool_calls": [{"name": "search_providers", "args": {"query": "Sharp"}}]}
    )
    cli = ScriptedCli([_double_encoded_structured_then_capped(inner)])
    model = ChatClaudeCli(runner=cli).bind_tools([SEARCH])

    reply = await model.ainvoke([HumanMessage("find Sharp")])

    assert len(cli.calls) == 1
    assert reply.content == ""
    assert [(c["name"], c["args"]) for c in reply.tool_calls] == [
        ("search_providers", {"query": "Sharp"})
    ]
    assert reply.response_metadata["claude_cli_failures"] == []


async def test_rescued_json_is_still_validated_by_parse_reply() -> None:
    """A rescued object naming an unbound tool is rejected by ``parse_reply`` and retried once."""
    inner = json.dumps({"text": "", "tool_calls": [{"name": "invented_tool", "args": {}}]})
    cli = ScriptedCli(
        [
            _double_encoded_structured_then_capped(inner),
            _cli_result({"text": "Done.", "tool_calls": []}),
        ]
    )

    reply = await ChatClaudeCli(runner=cli).bind_tools([SEARCH]).ainvoke([HumanMessage("hi")])

    assert len(cli.calls) == 2
    assert reply.content == "Done."
    assert "'invented_tool', not a tool" in cli.calls[1][1]


async def test_thinking_then_plain_text_json_is_rescued_without_native_tools() -> None:
    """R6 §4 (judge-opus shape): structured calls with ``native_tools=False`` and a thinking block
    still rescue first-turn plain-text JSON on ``error_max_turns``."""
    verdict = {"verdict": "PASS", "evidence": "Confirmed clearly."}
    cli = ScriptedCli([_plain_text_then_capped(json.dumps(verdict), thinking="checking criteria")])

    got = await shared_cli.call_cli(
        cli,
        ["claude", "-p"],
        "grade this",
        limit=30.0,
        structured=True,
        native_tools=False,
    )

    assert len(cli.calls) == 1
    assert got.answer == verdict
    assert got.failures == []


@pytest.mark.parametrize(
    "bad_output",
    [
        _plain_text_then_capped("I am sorry, I cannot help with that."),
        _double_encoded_structured_then_capped("Just plain prose, not JSON."),
    ],
)
async def test_non_json_first_turn_on_error_max_turns_is_not_rescued(bad_output: str) -> None:
    """Plain prose (in assistant text or single-key StructuredOutput) is retried, not rescued."""
    cli = ScriptedCli([bad_output, _cli_result({"text": "Hi.", "tool_calls": []})])

    reply = await ChatClaudeCli(runner=cli).ainvoke([HumanMessage("hi")])

    assert len(cli.calls) == 2
    assert reply.content == "Hi."
    assert [f["kind"] for f in reply.response_metadata["claude_cli_failures"]] == ["is_error"]


def test_every_call_runs_with_one_turn_and_nothing_of_claude_codes_own() -> None:
    argv = ChatClaudeCli().argv("system", {"type": "object"})

    assert argv[argv.index("--max-turns") + 1] == "1"
    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--setting-sources") + 1] == ""
    for flag in ("--no-session-persistence", "--strict-mcp-config", "--disable-slash-commands"):
        assert flag in argv
    assert argv[argv.index("--output-format") + 1] == "stream-json" and "--verbose" in argv
    assert "--bare" not in argv, "bare mode reads only an API key, never the subscription"


def test_a_call_may_carry_extra_keys_the_reply_ignores() -> None:
    """An "id" copied from the transcript's earlier calls no longer breaks the schema: a broken
    schema is what sent the CLI's model back to answer again, misled."""
    items = cli_module.reply_schema(["a"])["properties"]["tool_calls"]["items"]
    assert items.get("additionalProperties", True) is not False
    _, calls = parse_reply(
        {"text": "", "tool_calls": [{"id": "x", "name": "a", "args": {}}]}, ["a"]
    )
    assert [c["name"] for c in calls] == ["a"]


async def test_a_capped_run_is_retried_and_its_raw_output_kept(tmp_path: Path) -> None:
    cli = ScriptedCli(
        [
            _schema_broken_then_capped(),
            _cli_result(
                {"text": "", "tool_calls": [{"name": "search_providers", "args": {}}]},
                num_turns=2,
                stop_reason="tool_use",
                subtype="success",
            ),
        ]
    )
    model = ChatClaudeCli(runner=cli).bind_tools([SEARCH])

    reply = await model.ainvoke([HumanMessage("Book me at Sharp & Co")])

    assert [c["name"] for c in reply.tool_calls] == ["search_providers"]
    assert len(cli.calls) == 2
    assert cli.calls[1][1] == cli.calls[0][1], "the retry is the same clean prompt"
    meta = reply.response_metadata
    assert meta["claude_cli_attempts"] == 2
    assert meta["claude_cli_num_turns"] == 2
    assert meta["claude_cli_subtype"] == "success"
    assert [f["kind"] for f in meta["claude_cli_failures"]] == ["is_error"]
    assert "error_max_turns" in meta["claude_cli_failures"][0]["error"]
    debug = list((tmp_path / "cli-debug").glob("*.json"))
    assert len(debug) == 1
    kept = json.loads(debug[0].read_text())
    assert "Output does not match required schema" in kept["stdout"]
    assert kept["stdin"] == cli.calls[0][1]
    assert waits == [2.0]


async def test_an_outage_answered_after_extra_turns_is_retried_not_returned() -> None:
    """FX-01's red test: the CLI answered with the outage text after four internal turns (R5's
    re-run saw 3 or 4 on 6 of 8 calls); that answer is not a reply. The retry's tool call is."""
    cli = ScriptedCli(
        [
            _cli_result({"text": OUTAGE, "tool_calls": []}, num_turns=4, stop_reason="tool_use"),
            _cli_result(
                {"text": "", "tool_calls": [{"name": "search_providers", "args": {}}]},
                num_turns=2,
            ),
        ]
    )

    reply = await ChatClaudeCli(runner=cli).bind_tools([SEARCH]).ainvoke([HumanMessage("hi")])

    assert reply.content != OUTAGE
    assert [c["name"] for c in reply.tool_calls] == ["search_providers"]
    assert [f["kind"] for f in reply.response_metadata["claude_cli_failures"]] == ["turns"]


@pytest.mark.parametrize(
    ("out", "kind"),
    [
        (_cli_result(None, text=""), "empty"),
        ("Error: something went wrong", "not_json"),
        (
            _stream(
                {"type": "rate_limit_event", "rate_limit_info": {"status": "rejected"}},
                {"type": "result", "is_error": False, "result": "", "num_turns": 1},
            ),
            "rate_limit",
        ),
    ],
)
async def test_no_answer_is_retried_with_backoff_then_raised(out: str, kind: str) -> None:
    cli = ScriptedCli([out, out, out])

    with pytest.raises(CliCallError) as raised:
        await ChatClaudeCli(runner=cli).ainvoke([HumanMessage("hi")])

    assert len(cli.calls) == 3
    assert raised.value.kind == kind
    assert raised.value.debug_file, "the last failure's raw output is kept"
    # Doubling backoff; four times longer after a rate limit.
    assert waits == ([8.0, 16.0] if kind == "rate_limit" else [2.0, 4.0])


async def test_a_clean_answer_records_how_the_cli_run_went() -> None:
    cli = ScriptedCli(
        [_cli_result({"text": "Hello.", "tool_calls": []}, num_turns=2, stop_reason="tool_use")]
    )

    reply = await ChatClaudeCli(runner=cli).ainvoke([HumanMessage("hi")])

    meta = reply.response_metadata
    assert (meta["claude_cli_attempts"], meta["claude_cli_num_turns"]) == (1, 2)
    assert meta["claude_cli_stop_reason"] == "tool_use"
    assert meta["claude_cli_failures"] == []
    assert waits == []


# --- config and routing -----------------------------------------------------------------------


def _claude_cli_env(monkeypatch: pytest.MonkeyPatch, **extra: str) -> None:
    monkeypatch.setenv("CONCIERGE_MODEL_PROVIDER_FAST", "claude_cli")
    monkeypatch.setenv("CONCIERGE_MODEL_PROVIDER_DEEP", "claude_cli")
    # Any executable stands in for the CLI: nothing here runs it.
    monkeypatch.setenv("CONCIERGE_CLAUDE_CLI_PATH", sys.executable)
    for name, value in extra.items():
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize("env", ["staging", "production"])
def test_claude_cli_is_refused_outside_dev(monkeypatch: pytest.MonkeyPatch, env: str) -> None:
    monkeypatch.setenv("CONCIERGE_MODEL_PROVIDER_DEEP", "claude_cli")
    with pytest.raises(ValueError, match="local eval/dev only"):
        Settings(env=env)


def test_claude_cli_builds_the_cli_model_on_sonnet_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _claude_cli_env(monkeypatch)

    built = build_model(ModelTier.DEEP)

    assert isinstance(built, ChatClaudeCli)
    assert built.model == "sonnet" and built.cli == sys.executable
    assert built.max_concurrency == 4
    assert model_id_for(ModelTier.FAST) == model_id_for(ModelTier.DEEP) == "sonnet"
    assert build_model(ModelTier.FAST) is built, "one instance per model"


def test_a_missing_cli_is_a_model_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _claude_cli_env(monkeypatch, CONCIERGE_CLAUDE_CLI_PATH="no-such-claude-cli-anywhere")
    with pytest.raises(ModelConfigError, match="CONCIERGE_CLAUDE_CLI_PATH"):
        build_model(ModelTier.FAST)


def test_deepseek_routing_is_unchanged_beside_claude_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    """Additive: one tier on claude_cli leaves the other on DeepSeek exactly as before."""
    monkeypatch.setenv("CONCIERGE_MODEL_PROVIDER_FAST", "claude_cli")
    monkeypatch.setenv("CONCIERGE_CLAUDE_CLI_PATH", sys.executable)
    monkeypatch.setenv("CONCIERGE_MODEL_PROVIDER_DEEP", "deepseek")
    monkeypatch.setenv("CONCIERGE_DEEPSEEK_API_KEY", "sk-test-key")

    deep = build_model(ModelTier.DEEP)

    assert deep.model_name == "deepseek-v4-pro"
    assert str(deep.openai_api_base).rstrip("/") == "https://api.deepseek.com"
    assert isinstance(build_model(ModelTier.FAST), ChatClaudeCli)
    assert Settings().configured_providers == ("default", "deepseek")


def test_bedrock_stays_the_default_with_no_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "us.anthropic.claude-test-v1:0")

    built = build_model(ModelTier.FAST)

    assert type(built).__name__ == "ChatBedrockConverse"


# --- through the real graph -------------------------------------------------------------------


def _config(thread: str = "u1:cli-1") -> dict[str, Any]:
    return {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: USER,
            "thread_id": thread,
            MODALITY_CONFIG_KEY: "text",
        }
    }


async def test_a_booking_turn_runs_through_the_real_graph_on_the_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Caller asks → the CLI answers a hold call → gate holds it at the interrupt → the caller's
    yes commits it in ``confirm`` → the CLI, shown the tool result, answers in text."""
    _claude_cli_env(monkeypatch)
    hold_args = {
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "staff_name": "Geoffrey",
        "start_at": SLOT.isoformat(),
        "location_id": "loc_bne_valley",
    }
    cli = ScriptedCli(
        [
            _cli_result(
                {
                    "text": "",
                    "tool_calls": [{"name": "hold_create_booking", "args": hold_args}],
                }
            ),
            _cli_result({"text": "You're booked with Geoffrey at 3pm.", "tool_calls": []}),
        ]
    )
    monkeypatch.setattr(cli_module, "run_cli", cli)
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver())
    config = _config()

    held = await graph.ainvoke(
        {"messages": [{"role": "user", "content": "book me a Men's Haircut at 3pm"}]},
        config=config,
    )

    assert "__interrupt__" in held, "the hold call reached the gate and was held"
    assert len(cli.calls) == 1
    assert "hold_create_booking" in _system_prompt(cli.calls[0][0])
    assert await backend.my_bookings(USER) == [], "nothing commits before the yes"

    done = await graph.ainvoke(Command(resume={"confirmed": True}), config=config)

    assert len(cli.calls) == 2
    assert len(await backend.my_bookings(USER)) == 1
    hold_message = next(m for m in done["messages"] if isinstance(m, AIMessage) and m.tool_calls)
    call_id = hold_message.tool_calls[0]["id"]
    assert call_id.startswith("call_")
    answers = [m for m in done["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in answers] == [call_id], "answered exactly once"
    # The commit's answer, as ``confirm`` names it, is what the CLI is shown next.
    assert f'<tool_result tool="confirm_hold" call_id="{call_id}">' in cli.calls[1][1]
    assert done["messages"][-1].content == "You're booked with Geoffrey at 3pm."


async def test_a_read_turn_runs_through_the_real_graph_on_the_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _claude_cli_env(monkeypatch)
    cli = ScriptedCli(
        [
            _cli_result({"text": "", "tool_calls": [{"name": "my_bookings", "args": {}}]}),
            _cli_result({"text": "You have nothing booked.", "tool_calls": []}),
        ]
    )
    monkeypatch.setattr(cli_module, "run_cli", cli)
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver())

    result = await graph.ainvoke(
        {"messages": [{"role": "user", "content": "what have I booked?"}]}, config=_config()
    )

    assert len(cli.calls) == 2
    assert '<tool_result tool="my_bookings"' in cli.calls[1][1]
    assert result["messages"][-1].content == "You have nothing booked."


async def test_cr01_turn_one_reaches_the_search_through_the_real_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FX-01 through ``build_graph`` with the production model on a scripted CLI: CR-01's turn 1,
    whose CLI run called the search natively and was capped, still reaches ``search_providers``
    and its result reaches the model; the outage text never becomes the reply."""
    _claude_cli_env(monkeypatch)
    cli = ScriptedCli(
        [
            _native_calls_then_capped(
                ("search_providers", {"query": "Sharp"}), ("current_date", {})
            ),
            _cli_result({"text": "Sharp and Co. has Monday at three. Want it?", "tool_calls": []}),
        ]
    )
    monkeypatch.setattr(cli_module, "run_cli", cli)
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver())

    result = await graph.ainvoke(
        {"messages": [{"role": "user", "content": "Book me at Sharp & Co on Monday at 3pm"}]},
        config=_config(),
    )

    called = [
        c["name"] for m in result["messages"] if isinstance(m, AIMessage) for c in m.tool_calls
    ]
    assert "search_providers" in called and "current_date" not in called
    assert len(cli.calls) == 2
    assert '<tool_result tool="search_providers"' in cli.calls[1][1]
    assert result["messages"][-1].content == "Sharp and Co. has Monday at three. Want it?"
