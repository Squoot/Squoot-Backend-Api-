"""The brain's ``claude_cli`` model provider: Claude through the local Claude Code CLI.

**LOCAL EVAL/DEV ONLY.** Each model call is one ``claude -p`` subprocess on the owner's own Claude
subscription (no API key), the way the golden-set judge already answers
(``evals/grading/judge.py::ClaudeCliModel``). ``Settings`` refuses it outside a dev environment;
no deployed service ever runs a CLI.

The CLI has no native tool calling for tools that live in this process, so tool calling is done
in the prompt and checked in code:

- the message list (system, caller, assistant turns with their tool calls, tool results) is
  serialised into one transcript, and the bound tools' JSON schemas are listed after the system
  prompt;
- the CLI is asked, through ``--json-schema``, for exactly one object
  ``{"text": "...", "tool_calls": [{"name": ..., "args": {...}}]}``: several calls at once, as a
  native tool-calling model may make, and ``text`` may be empty when calling;
- that object becomes an ``AIMessage`` whose ``tool_calls`` carry fresh ``call_<hex>`` ids. A name
  that is not a bound tool, or args that are not an object, is a malformed reply: the call is
  made once more with the error appended, and a second malformed reply raises
  :class:`MalformedReply`. Never a fallback reply: words the model did not mean as its answer
  would reach the caller as if they were (golden round 5, FX-01).

A CLI run that gives no answer (an error, a rate limit, an empty answer, more CLI turns than one
clean answer takes) is retried with backoff and then raised (``concierge.claude_cli.call_cli``),
its raw output written to a debug file. ``response_metadata`` records, per call, the CLI's
``num_turns``, ``stop_reason`` and ``subtype``, how many attempts it took and why the failed ones
failed, for the eval trace.

The graph only ever ``ainvoke``s its model (``brain/graph.py``, ``brain/title.py``,
``brain/repeat_ask.py``, ``evals/metrics.py``), on a model from ``bind_tools`` or a bare one; a
streamed run (``astream``) receives the one final message, which LangChain's default does with no
code here. Every call runs the CLI with no tools of its own, one model turn, no MCP servers, no
saved session, none of the owner's settings, skills or slash commands
(``concierge.claude_cli.ISOLATION_FLAGS``), from an empty temporary directory (no ``CONVENTIONS.md`` is
found), under a wall-clock limit and a process-wide bound on how many CLIs run at once.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
import weakref
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

from concierge.claude_cli import ISOLATION_FLAGS, CliAnswer, CliRunner, call_cli, run_cli

logger = logging.getLogger(__name__)

#: Past this many bytes the system prompt rides stdin, not argv: one argv string is capped at
#: 128 KiB on Linux (MAX_ARG_STRLEN), and the concierge prompt plus tool schemas can grow.
_ARGV_SYSTEM_PROMPT_MAX_BYTES = 100_000

PROTOCOL = """\
# How you answer (machine protocol)

You are the assistant in the conversation transcript you are given. You cannot run tools
yourself: to use one, request it in "tool_calls", and its result comes back to you in a later
<tool_result> turn of the transcript. No tool has run or failed until a <tool_result> says so.
The one tool you can call directly is StructuredOutput: give your whole answer, every tool
request included, through it, as ONLY one JSON object of this shape:

{"text": "<what you say to the caller now; may be empty when you call tools>",
 "tool_calls": [{"name": "<tool name>", "args": {<arguments>}}]}

- "tool_calls" is [] when you need no tool. You may call several tools at once, as a native
  tool-calling model would, when they do not depend on each other.
- Request only the tools listed under "# Tools you may request", with "args" matching that
  tool's JSON Schema "parameters". Never invent a tool, never wrap the JSON in markdown, never
  add other keys. You cannot call those tools directly: only "tool_calls" requests them.
- Never call a tool and also tell the caller its result in the same reply: you do not have it yet.
"""


#: The heading of the bound tools' schemas: tools the model requests in "tool_calls", never tools
#: it can call itself (the CLI gives it none).
TOOLS_HEADING = '# Tools you may request in "tool_calls" (you cannot call them directly)'


class MalformedReply(ValueError):
    """The CLI's answer is not a usable ``{"text", "tool_calls"}`` object."""


# One bound per event loop, shared by every instance in the process: the eval builds a model per
# tier, and two tiers on one subscription share one rate limit. Keyed weakly on the loop because
# an ``asyncio.Semaphore`` is bound to the loop that first waits on it.
_SEMAPHORES: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)


def _semaphore(limit: int) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    semaphore = _SEMAPHORES.get(loop)
    if semaphore is None:
        semaphore = asyncio.Semaphore(max(1, limit))
        _SEMAPHORES[loop] = semaphore
    return semaphore


# --------------------------------------------------------------------------- serialisation


def content_text(content: Any) -> str:
    """A message's content as plain text: text blocks joined, every other block (a Converse
    ``cachePoint``, an image) dropped."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return "" if content is None else str(content)


def serialise(messages: Sequence[BaseMessage]) -> tuple[str, str]:
    """``(system prompt, transcript)``: the leading system messages joined, then every other
    message as one tagged turn. A system message after the first non-system one stays in the
    transcript, in its place, as a ``<system_note>``."""
    system: list[str] = []
    turns: list[str] = []
    names_by_id: dict[str, str] = {}
    leading = True
    for message in messages:
        text = content_text(message.content)
        if isinstance(message, SystemMessage):
            if leading:
                system.append(text)
            else:
                turns.append(f"<system_note>\n{text}\n</system_note>")
            continue
        leading = False
        if isinstance(message, HumanMessage):
            turns.append(f"<caller>\n{text}\n</caller>")
        elif isinstance(message, AIMessage):
            calls = [
                {"id": call.get("id"), "name": call["name"], "args": call["args"]}
                for call in message.tool_calls
            ]
            for call in message.tool_calls:
                if call.get("id"):
                    names_by_id[str(call["id"])] = call["name"]
            body = text
            if calls:
                body += f"\n<tool_calls>{json.dumps(calls, ensure_ascii=False, default=str)}"
                body += "</tool_calls>"
            turns.append(f"<assistant>\n{body.strip()}\n</assistant>")
        elif isinstance(message, ToolMessage):
            name = message.name or names_by_id.get(message.tool_call_id, "")
            turns.append(
                f'<tool_result tool="{name}" call_id="{message.tool_call_id}">\n{text}\n'
                "</tool_result>"
            )
        else:
            turns.append(f"<{message.type}>\n{text}\n</{message.type}>")
    return "\n\n".join(s for s in system if s), "\n\n".join(turns)


def tool_specs(tools: Sequence[Any]) -> list[dict[str, Any]]:
    """Each bound tool as ``{"name", "description", "parameters"}`` (its JSON Schema)."""
    specs: list[dict[str, Any]] = []
    for tool in tools:
        converted = tool if _is_openai_tool(tool) else convert_to_openai_tool(tool)
        specs.append(dict(converted["function"]))
    return specs


def _is_openai_tool(tool: Any) -> bool:
    return (
        isinstance(tool, dict)
        and tool.get("type") == "function"
        and isinstance(tool.get("function"), dict)
    )


def reply_schema(names: Sequence[str]) -> dict[str, Any]:
    """The ``--json-schema`` the CLI validates its answer against."""
    calls: dict[str, Any]
    if names:
        calls = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "enum": list(names)},
                    "args": {"type": "object"},
                },
                "required": ["name", "args"],
                # Extra keys in a call (an "id" copied from the transcript's earlier calls) are
                # ignored, not refused: a refused answer is what sent the CLI's model back to
                # answer again, misled (FX-01).
            },
        }
    else:
        calls = {"type": "array", "maxItems": 0}
    return {
        "type": "object",
        "properties": {"text": {"type": "string"}, "tool_calls": calls},
        "required": ["text", "tool_calls"],
        "additionalProperties": False,
    }


def build_prompts(
    messages: Sequence[BaseMessage], specs: Sequence[dict[str, Any]]
) -> tuple[str, str]:
    """``(system prompt for argv, stdin)``. The concierge's own system prompt stays the system
    prompt, with the protocol and the tools after it, unless that is too long for one argv
    string: then the system prompt is only the protocol and the rest leads stdin."""
    system, transcript = serialise(messages)
    tools = (
        TOOLS_HEADING
        + "\n\n"
        + (
            json.dumps(list(specs), ensure_ascii=False, default=str)
            if specs
            else "(none: reply in text)"
        )
    )
    ask = (
        "# Conversation so far\n\n"
        f"{transcript}\n\n"
        "Now call the StructuredOutput tool with the assistant's next turn as its arguments "
        "(do not write JSON as plain text)."
    )
    full_system = "\n\n".join(part for part in (system, PROTOCOL, tools) if part)
    if len(full_system.encode("utf-8")) <= _ARGV_SYSTEM_PROMPT_MAX_BYTES:
        return full_system, ask
    return PROTOCOL, "\n\n".join(
        part for part in (f"# Your instructions\n\n{system}" if system else "", tools, ask) if part
    )


# ----------------------------------------------------------------------------------- parsing

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def _loads_object(text: str) -> Any:
    stripped = text.strip()
    fenced = _FENCE.match(stripped)
    if fenced:
        stripped = fenced.group(1)
    try:
        return json.loads(stripped)
    except ValueError:
        start, end = stripped.find("{"), stripped.rfind("}")
        if 0 <= start < end:
            try:
                return json.loads(stripped[start : end + 1])
            except ValueError:
                pass
    raise MalformedReply("the answer is not a JSON object")


def parse_reply(raw: Any, names: Sequence[str]) -> tuple[str, list[dict[str, Any]]]:
    """``(text, tool calls)`` from the CLI's answer (an object, or text holding one). Raises
    :class:`MalformedReply` naming what is wrong."""
    obj = _loads_object(raw) if isinstance(raw, str) else raw
    if not isinstance(obj, dict):
        raise MalformedReply("the answer is not a JSON object")
    text = obj.get("text", "")
    if text is None:
        text = ""
    if not isinstance(text, str):
        raise MalformedReply('"text" is not a string')
    raw_calls = obj.get("tool_calls") or []
    if not isinstance(raw_calls, list):
        raise MalformedReply('"tool_calls" is not a list')
    calls: list[dict[str, Any]] = []
    for index, call in enumerate(raw_calls):
        if not isinstance(call, dict):
            raise MalformedReply(f"tool_calls[{index}] is not an object")
        name = call.get("name")
        if name not in names:
            known = ", ".join(names) or "none"
            raise MalformedReply(f"tool_calls[{index}] names {name!r}, not a tool (tools: {known})")
        args = call.get("args", {})
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                raise MalformedReply(f"tool_calls[{index}].args is not a JSON object") from None
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise MalformedReply(f"tool_calls[{index}].args is not a JSON object")
        calls.append(
            {"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:24]}", "type": "tool_call"}
        )
    if not text.strip() and not calls:
        raise MalformedReply('both "text" and "tool_calls" are empty')
    return text, calls


def _usage(result: dict[str, Any]) -> tuple[int, int, int, int]:
    """``(input, output, cache read, cache creation)`` tokens the CLI reported, zeros if none."""
    usage = result.get("usage")
    if not isinstance(usage, dict):
        return 0, 0, 0, 0

    def number(key: str) -> int:
        value = usage.get(key)
        return int(value) if isinstance(value, int | float) else 0

    read, created = number("cache_read_input_tokens"), number("cache_creation_input_tokens")
    return number("input_tokens") + read + created, number("output_tokens"), read, created


def _reported_model(result: dict[str, Any]) -> str | None:
    usage = result.get("modelUsage")
    if isinstance(usage, dict) and usage:
        return str(next(iter(usage)))
    return None


def _run_record(got: CliAnswer) -> dict[str, Any]:
    """What one answered CLI call says about how it went, for ``response_metadata``."""
    result = got.result
    return {
        "attempts": got.attempts,
        "num_turns": got.num_turns,
        "stop_reason": result.get("stop_reason"),
        "subtype": result.get("subtype"),
        "failures": [{"kind": f["kind"], "error": f["error"][:300]} for f in got.failures],
        "native_calls": got.native_calls,
    }


# ------------------------------------------------------------------------------------- model


class ChatClaudeCli(BaseChatModel):
    """A LangChain chat model answered by ``claude -p`` (see the module docstring)."""

    model: str = "sonnet"
    cli: str = "claude"
    timeout_seconds: float = 120.0
    max_concurrency: int = 4
    #: How many times one CLI run is tried before the call raises, and the first wait between
    #: tries (doubled each time; four times longer after a rate limit).
    retry_attempts: int = 3
    retry_backoff_seconds: float = 2.0
    #: Where a failed CLI run's raw output is written; empty: ``claude_cli.DEFAULT_DEBUG_DIR``.
    debug_dir: str = ""
    #: The CLI seam; ``None`` runs :func:`concierge.claude_cli.run_cli`, looked up on this
    #: module at call time so a test can replace it there.
    runner: Callable[..., Any] | None = Field(default=None, exclude=True)

    @property
    def _llm_type(self) -> str:
        return "claude-cli"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model, "cli": self.cli}

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Bind ``tools`` as their JSON schemas. ``tool_choice`` is accepted and ignored: the
        model is never forced to call (nothing in the graph forces it either)."""
        del tool_choice
        formatted = [convert_to_openai_tool(tool) for tool in tools]
        return self.bind(tools=formatted, **kwargs)

    def argv(self, system_prompt: str, schema: dict[str, Any]) -> list[str]:
        """One answer, nothing of Claude Code's own (``ISOLATION_FLAGS``), the system prompt
        replacing Claude Code's. ``stream-json`` so a failed run's debug file shows every
        turn the CLI took, not only its result."""
        return [
            self.cli,
            "-p",
            "--model",
            self.model,
            "--output-format",
            "stream-json",
            "--verbose",
            "--json-schema",
            json.dumps(schema, sort_keys=True),
            *ISOLATION_FLAGS,
            "--system-prompt",
            system_prompt,
        ]

    async def _call(self, system_prompt: str, stdin: str, schema: dict[str, Any]) -> CliAnswer:
        """One answer from the CLI, retried with backoff (``claude_cli.call_cli``). Raises
        :class:`~concierge.claude_cli.CliCallError` when every try failed."""
        runner: CliRunner = self.runner or run_cli
        async with _semaphore(self.max_concurrency):
            return await call_cli(
                runner,
                self.argv(system_prompt, schema),
                stdin,
                limit=self.timeout_seconds,
                structured=True,
                attempts=self.retry_attempts,
                backoff_seconds=self.retry_backoff_seconds,
                debug_dir=Path(self.debug_dir) if self.debug_dir else None,
                label=f"brain-{self.model}",
                native_tools=True,
            )

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        specs = tool_specs(kwargs.get("tools") or [])
        names = [str(spec["name"]) for spec in specs]
        system_prompt, stdin = build_prompts(messages, specs)
        schema = reply_schema(names)

        totals = [0, 0, 0, 0]
        model_name: str | None = None
        answer: Any = None
        error: MalformedReply | None = None
        text: str = ""
        calls: list[dict[str, Any]] = []
        runs: list[dict[str, Any]] = []
        for _ in range(2):
            prompt = stdin
            if error is not None:
                shown = answer if isinstance(answer, str) else json.dumps(answer, default=str)
                prompt += (
                    f"\n\nYour previous answer could not be used: {error}. It was:\n"
                    f"{shown[:2000]}\nAnswer again with only the one JSON object."
                )
            got = await self._call(system_prompt, prompt, schema)
            answer, result = got.answer, got.result
            runs.append(_run_record(got))
            totals = [a + b for a, b in zip(totals, _usage(result), strict=True)]
            model_name = _reported_model(result) or model_name
            try:
                text, calls = parse_reply(answer, names)
                error = None
                break
            except MalformedReply as exc:
                logger.warning("claude_cli: malformed answer (answer %d): %s", len(runs), exc)
                error = exc
        if error is not None:
            # Two malformed answers: an error, never their words as if they were a reply.
            raise MalformedReply(f"two malformed answers from the claude CLI; the last: {error}")

        input_tokens, output_tokens, cache_read, cache_created = totals
        usage = UsageMetadata(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            input_token_details={"cache_read": cache_read, "cache_creation": cache_created},
        )
        last = runs[-1]
        message = AIMessage(
            content=text,
            tool_calls=calls,
            usage_metadata=usage,
            response_metadata={
                "model_name": model_name or self.model,
                # CLI runs this answer took, failed tries included.
                "claude_cli_attempts": sum(r["attempts"] for r in runs),
                "claude_cli_malformed": len(runs) - 1,
                "claude_cli_num_turns": last["num_turns"],
                "claude_cli_stop_reason": last["stop_reason"],
                "claude_cli_subtype": last["subtype"],
                "claude_cli_failures": [f for r in runs for f in r["failures"]],
                # Tools the model called natively in its first turn, read as its request.
                "claude_cli_native_calls": sum(r["native_calls"] for r in runs),
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Sync entry, for completeness: nothing in the brain calls a model synchronously."""
        return asyncio.run(self._agenerate(messages, stop, None, **kwargs))
