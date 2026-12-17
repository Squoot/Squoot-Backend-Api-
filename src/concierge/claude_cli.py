"""Running the local Claude Code CLI (``claude -p``) as a subprocess: LOCAL EVAL/DEV ONLY.

Shared by the golden-set judge (``evals/grading/judge.py::ClaudeCliModel``) and the brain's
``claude_cli`` model provider (``brain/claude_cli_model.py``). Both answer on the owner's own
Claude subscription through the CLI, with no API key; neither is ever a deployed configuration.

**One answer per call, or an error.** A ``--json-schema`` call is answered through the CLI's own
``StructuredOutput`` tool: a clean call is two CLI turns (the tool call, then its ack). When the
answer breaks the schema, or when the model calls a tool of its own (the concierge's tools are
named in its prompt, so it calls ``search_providers`` natively), the CLI hands the model an
*error* tool result ("No such tool available") and lets it go on, and the model reads that error
as its booking tools failing: "I can't check times right now" (golden round 5, FX-01; the native
calls were caught in the raw output of CR-01 on 2026-12-12, see ``companions/fix-list-r5.md``).
:data:`ISOLATION_FLAGS` therefore caps the CLI at one turn (``--max-turns 1``; the
``StructuredOutput`` ack is not counted), so the call ends as ``error_max_turns`` before the
model sees the error. A first turn of native tool calls is then read as the tool request it is
(:func:`native_first_turn`); anything else is retried from a clean prompt. Every failure (a non-zero exit, an error result, a rate limit, no answer, more turns
than one clean call takes, output that is not the CLI's JSON) is retried with backoff and then
raised as :class:`CliCallError`; never turned into a reply. The raw stdout of every failed call is
written to a debug file (:func:`write_debug`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: ``(argv, stdin, cwd, timeout) -> (exit code, stdout, stderr)``: the test seam for the CLI.
CliRunner = Callable[[list[str], str, str, float], Awaitable[tuple[int, str, str]]]

#: What every call runs without: no built-in tools (only the CLI's own ``StructuredOutput``), one
#: model turn, no saved session, no MCP server, no user/project/local settings (so no hooks,
#: plugins or permission rules of the owner's own setup) and no skills or slash commands. The
#: caller adds ``--system-prompt`` (replacing Claude Code's) and runs from an empty directory, so
#: no ``CONVENTIONS.md`` is found either. Never ``--bare``: it reads only an API key, never the
#: subscription.
ISOLATION_FLAGS: tuple[str, ...] = (
    "--tools",
    "",
    "--max-turns",
    "1",
    "--no-session-persistence",
    "--strict-mcp-config",
    "--setting-sources",
    "",
    "--disable-slash-commands",
)

#: CLI turns a clean structured-output call takes: the ``StructuredOutput`` call and its ack
#: (measured on CLI 2.1.346 with ``--max-turns 1``). More means the model was sent back to answer
#: again inside the CLI.
CLEAN_STRUCTURED_TURNS = 2

#: Where a failed call's raw output goes when no directory is configured.
DEFAULT_DEBUG_DIR = Path(tempfile.gettempdir()) / "concierge-claude-cli"

#: The wait between tries: a module attribute so a test can make it instant.
_sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep

_RATE_LIMIT_WORDS = re.compile(r"rate.?limit|usage limit|limit reached|overloaded|\b429\b", re.I)


async def run_cli(argv: list[str], stdin: str, cwd: str, limit: float) -> tuple[int, str, str]:
    """Run ``argv`` in ``cwd`` with ``stdin`` piped in; past ``limit`` seconds the process is
    killed and ``TimeoutError`` raised."""
    process = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=cwd,
    )
    try:
        out, err = await asyncio.wait_for(process.communicate(stdin.encode("utf-8")), limit)
    except TimeoutError:
        process.kill()
        await process.wait()
        raise
    return process.returncode or 0, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")


class CliCallError(RuntimeError):
    """A CLI call that gave no usable answer. ``kind`` says how: ``exit``, ``timeout``,
    ``not_json``, ``rate_limit``, ``is_error``, ``turns``, ``empty``. ``debug_file`` is where its
    raw output was written, when it was."""

    def __init__(self, message: str, *, kind: str, attempts: int = 1, debug_file: str = "") -> None:
        super().__init__(message)
        self.kind = kind
        self.attempts = attempts
        self.debug_file = debug_file


@dataclass
class CliAnswer:
    """One successful CLI call: the structured answer (or the result text when the CLI gave no
    structured output), the CLI's result object, and how the call went."""

    answer: Any
    result: dict[str, Any]
    attempts: int = 1
    #: One entry per failed attempt before this one: ``{"kind", "error", "debug_file"}``.
    failures: list[dict[str, str]] = field(default_factory=list)
    #: How many tools the model called natively in its first turn, read as its answer
    #: (:func:`native_first_turn`); 0 for an answer given through ``StructuredOutput``.
    native_calls: int = 0

    @property
    def num_turns(self) -> int | None:
        turns = self.result.get("num_turns")
        return turns if isinstance(turns, int) else None


def result_of(out: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """``(the CLI's result object, every event)`` from ``--output-format json`` (one object) or
    ``stream-json`` (one object per line, the result last). ``(None, events)`` when there is no
    result object."""
    stripped = out.strip()
    if not stripped:
        return None, []
    try:
        whole = json.loads(stripped)
    except ValueError:
        whole = None
    if isinstance(whole, dict):
        return (whole if whole.get("type", "result") == "result" else None), [whole]
    events: list[dict[str, Any]] = []
    for line in stripped.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    result = next((e for e in reversed(events) if e.get("type") == "result"), None)
    return result, events


def _rate_limited(result: dict[str, Any], events: Sequence[dict[str, Any]]) -> bool:
    if result.get("api_error_status") == 429:
        return True
    for event in events:
        info = event.get("rate_limit_info") if event.get("type") == "rate_limit_event" else None
        if isinstance(info, dict) and info.get("status") == "rejected":
            return True
    return False


def check(code: int, out: str, err: str, *, structured: bool) -> CliAnswer:
    """The answer of one finished CLI run, or :class:`CliCallError` naming why there is none.
    ``structured``: the call asked for ``--json-schema`` output, so a clean call has a
    ``structured_output`` object and takes :data:`CLEAN_STRUCTURED_TURNS` turns."""
    result, events = result_of(out)
    if code != 0 and result is None:
        kind = "rate_limit" if _RATE_LIMIT_WORDS.search(err + out) else "exit"
        raise CliCallError(f"claude exited {code}: {err.strip()[:300]}", kind=kind)
    if result is None:
        raise CliCallError("claude printed no result object", kind="not_json")
    text = result.get("result")
    if _rate_limited(result, events):
        raise CliCallError(f"claude was rate limited: {str(text)[:300]}", kind="rate_limit")
    if result.get("is_error") or code != 0:
        detail = text if isinstance(text, str) and text else result.get("errors") or ""
        reason = f"{result.get('subtype', 'error')}: {str(detail)[:300]}"
        kind = "rate_limit" if _RATE_LIMIT_WORDS.search(str(detail)) else "is_error"
        raise CliCallError(f"claude reported an error ({reason})", kind=kind)
    turns = result.get("num_turns")
    if structured and isinstance(turns, int) and turns > CLEAN_STRUCTURED_TURNS:
        raise CliCallError(
            f"claude took {turns} turns for one answer (a clean one takes "
            f"{CLEAN_STRUCTURED_TURNS}): the model was sent back to answer again",
            kind="turns",
        )
    answer = result.get("structured_output")
    if structured and isinstance(answer, dict):
        return CliAnswer(answer, result)
    if isinstance(text, str) and text.strip():
        return CliAnswer(text, result)
    raise CliCallError("claude gave an empty answer", kind="empty")


#: The CLI's own tool a ``--json-schema`` answer is given through.
STRUCTURED_TOOL = "StructuredOutput"

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def _parse_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    fenced = _FENCE.match(stripped)
    if fenced:
        stripped = fenced.group(1).strip()
    if not stripped.startswith("{"):
        return None
    try:
        parsed = json.loads(stripped)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def first_turn_json(events: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """A JSON object the model answered in its first turn (before any ``user`` event) when the
    CLI ended in ``error_max_turns`` instead of returning ``structured_output``; else ``None``.

    Rescues the two shapes seen in golden round 6:
    - assistant plain ``text`` (no ``tool_use`` in Turn 1) that parses as a JSON object (optional
      markdown fences stripped);
    - one ``StructuredOutput`` call whose only key ``"text"`` holds a JSON string of the real
      answer (double-encoded, which failed the CLI's schema check before Turn 2 hit the cap).
    """
    texts: list[str] = []
    tool_uses: list[dict[str, Any]] = []
    for event in events:
        kind = event.get("type")
        if kind == "user":
            break
        if kind != "assistant":
            continue
        message = event.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                texts.append(block["text"])
            elif block.get("type") == "tool_use":
                tool_uses.append(block)
    if not tool_uses:
        return _parse_json_object("".join(texts))
    if len(tool_uses) == 1 and tool_uses[0].get("name") == STRUCTURED_TOOL:
        inp = tool_uses[0].get("input")
        if isinstance(inp, dict) and list(inp.keys()) == ["text"] and isinstance(inp["text"], str):
            return _parse_json_object(inp["text"])
    return None


def native_first_turn(events: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """The model's first turn as a ``{"text", "tool_calls"}`` answer, when it called tools of
    its own in it instead of answering through ``StructuredOutput``; else ``None``.

    The run that showed FX-01's cause (CR-01, 2026-12-12, three tries out of three): the model
    called ``current_date`` and ``search_providers`` as native tools, the CLI answered each "No
    such tool available" as an error, and, left more turns, the model told the caller the system
    was down. Its first turn, made before it saw any error, is exactly the tool request a native
    tool-calling model makes; read here, it goes through the same checks as a structured answer
    (an unknown name is still a malformed reply). Anything said or called after the first tool
    result is left out: that was the model answering a failure."""
    text: list[str] = []
    calls: list[dict[str, Any]] = []
    for event in events:
        kind = event.get("type")
        if kind == "user":
            break
        if kind != "assistant":
            continue
        message = event.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                text.append(block["text"])
            elif block.get("type") == "tool_use":
                if block.get("name") == STRUCTURED_TOOL:
                    return None
                calls.append({"name": block.get("name"), "args": block.get("input") or {}})
    if not calls:
        return None
    return {"text": "".join(text).strip(), "tool_calls": calls}


def write_debug(
    directory: Path,
    label: str,
    *,
    argv: Sequence[str],
    stdin: str,
    code: int | None,
    out: str,
    err: str,
    error: str,
) -> str:
    """Write one failed call's raw output (and what it was asked) to a file under ``directory``;
    return its path, or "" when it could not be written (a debug file never fails a call). The
    system prompt is left out of the argv copy: it is the same on every call and long."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        path = directory / f"{stamp}-{label}-{uuid.uuid4().hex[:8]}.json"
        shown = list(argv)
        if "--system-prompt" in shown:
            at = shown.index("--system-prompt") + 1
            if at < len(shown):
                shown[at] = f"<{len(shown[at])} chars>"
        body = {
            "error": error,
            "exit_code": code,
            "argv": shown,
            "stdin": stdin,
            "stdout": out,
            "stderr": err,
        }
        path.write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return str(path)
    except OSError:
        logger.warning("claude_cli: could not write the debug file under %s", directory)
        return ""


async def call_cli(
    runner: CliRunner,
    argv: list[str],
    stdin: str,
    *,
    limit: float,
    structured: bool,
    attempts: int = 3,
    backoff_seconds: float = 2.0,
    debug_dir: Path | None = None,
    label: str = "call",
    cwd_prefix: str = "concierge-claude-cli-",
    sleep: Callable[[float], Awaitable[Any]] | None = None,
    native_tools: bool = False,
) -> CliAnswer:
    """Run the CLI until it gives an answer, at most ``attempts`` times, waiting
    ``backoff_seconds * 2**n`` between tries (four times that after a rate limit). Every failed
    attempt's raw output goes to a debug file; the last failure is raised as
    :class:`CliCallError`, never answered around.

    ``native_tools``: a run that ended in an error or in extra turns because the model called
    tools of its own in its first turn answers with those calls (:func:`native_first_turn`),
    counted in :attr:`CliAnswer.native_calls`. Needs ``stream-json`` output: plain ``json`` keeps
    no turns."""
    failures: list[dict[str, str]] = []
    directory = debug_dir or DEFAULT_DEBUG_DIR
    tries = max(1, attempts)
    for attempt in range(1, tries + 1):
        code: int | None = None
        out = err = ""
        try:
            with tempfile.TemporaryDirectory(prefix=cwd_prefix) as cwd:
                code, out, err = await runner(argv, stdin, cwd, limit)
            answer = check(code, out, err, structured=structured)
        except TimeoutError:
            failure = CliCallError(f"claude did not answer within {limit:g}s", kind="timeout")
        except CliCallError as exc:
            failure = exc
            result, events = result_of(out)
            native = (
                native_first_turn(events)
                if native_tools and exc.kind in ("is_error", "turns")
                else None
            )
            if native is not None:
                logger.info(
                    "claude_cli: %s answered with %d native tool call(s) in its first turn",
                    label,
                    len(native["tool_calls"]),
                )
                return CliAnswer(
                    native,
                    result or {},
                    attempts=attempt,
                    failures=failures,
                    native_calls=len(native["tool_calls"]),
                )
            rescued = (
                first_turn_json(events)
                if structured
                and exc.kind != "rate_limit"
                and isinstance(result, dict)
                and result.get("subtype") == "error_max_turns"
                else None
            )
            if rescued is not None:
                logger.info(
                    "claude_cli: %s rescued first-turn JSON answer from error_max_turns",
                    label,
                )
                return CliAnswer(
                    rescued,
                    result or {},
                    attempts=attempt,
                    failures=failures,
                )
        else:
            answer.attempts = attempt
            answer.failures = failures
            return answer
        debug_file = write_debug(
            directory,
            label,
            argv=argv,
            stdin=stdin,
            code=code,
            out=out,
            err=err,
            error=str(failure),
        )
        failures.append({"kind": failure.kind, "error": str(failure), "debug_file": debug_file})
        logger.warning(
            "claude_cli: %s attempt %d/%d failed (%s): %s; raw output: %s",
            label,
            attempt,
            tries,
            failure.kind,
            failure,
            debug_file or "not written",
        )
        if attempt < tries:
            wait = backoff_seconds * (2 ** (attempt - 1))
            await (sleep or _sleep)(wait * 4 if failure.kind == "rate_limit" else wait)
    last = failures[-1]
    raise CliCallError(
        f"claude gave no usable answer after {tries} attempt(s): {last['error']}",
        kind=last["kind"],
        attempts=tries,
        debug_file=last["debug_file"],
    )
