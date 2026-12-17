"""The ``--trace`` transcript: what each repetition did, turn by turn, as plain JSON data.

A run record says whether a scenario passed. With ``--trace`` it also says how: per turn, the
caller's words, every model pass's tool calls (name and arguments), a short gist of each result,
what the confirm gate did, the reply, and the turn's cost. ``report.py`` renders it as HTML.

Built from the :class:`~concierge.evals.trace.RunTrace` the runner already records, after the run:
nothing here touches the graph, the model or the backend. It is stored on the record as
``scenario_outcomes[i].traces`` (see ``records.py``) and is absent when ``--trace`` is off.

Schema of one repetition (``repetition_transcript``)::

    {"repetition": 0, "passed": true, "diverged_at_turn": null,
     "tool_sequence": ["search_providers", "hold_create_booking"],
     "failures": [{"assertion": "ToolSequenceAssertion", "turn": null, "reason": "...",
                   "subjective": false}],
     "turns": [{"turn": 1, "kind": "message", "caller": "Book a men's haircut ...",
                "passes": [{"pass": 1, "tool_calls": [{"name": "search_providers",
                                                       "args": {...}, "result": "3 result(s): ..."}]},
                           {"pass": 2, "tool_calls": []}],
                "gate": [{"event": "hold_proposed", "detail": "hold_create_booking"},
                         {"event": "confirm_interrupt", "detail": "Shall I book ...?"}],
                "reply": "...", "model_calls": 2, "prompt_tokens": null, "seconds": 0.41,
                "failed_assertions": [{"assertion": "...", "reason": "..."}]}]}

Gate events: ``hold_proposed`` (a ``hold_*`` call the gate held), ``hold_refused`` (a ``hold_*``
call answered with a refusal; detail is the refusal), ``confirm_interrupt`` (the gate paused for a
yes; detail is the read-back), ``commit``, ``released`` (the held write ended without a commit:
declined, refused at commit, or lapsed; detail is ``confirm``'s answer) and ``unclear`` (the answer
was neither, and the same hold is still open).

Data: the stub only (``run.py`` refuses ``--trace`` with ``--backend real``), so every argument and
result is a ``StubBackend`` fixture and the caller is the fixed fake eval principal. Handles in
arguments and results are shown as the stub identifier they stand for, the way ``tool_args``
assertions grade them. Replies are recorded exactly as produced: a handle read out to the caller is
the evidence for the ``NoHandleSpokenAssertion`` failure, not something to hide.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

from concierge.evals.assertions import ToolSequenceAssertion, is_subjective
from concierge.evals.trace import RunTrace, TurnKind, TurnTrace

if TYPE_CHECKING:
    from concierge.evals.assertions import Assertion, AssertionResult

#: A handle as ``tools/handles.py`` mints them (the same shape ``assertions._SPOKEN_HANDLE`` uses).
HANDLE_PATTERN = re.compile(r"\bh_[0-9a-f]{8,}\b")

#: How much of a prose tool result is kept.
RESULT_PREFIX_CHARS = 200

#: How many items of a list result are named in its gist.
_GIST_ITEMS = 3

#: Keys read, in order, to name one item of a list result.
_LABEL_KEYS = ("name", "business_name", "title", "service", "label", "area")
_WHEN_KEYS = ("start_at", "starts_at", "day", "date")


def collect_handles(trace: RunTrace) -> set[str]:
    """Every handle that appears in a tool call's arguments or result in ``trace``."""
    found: set[str] = set()
    for turn in trace.turns:
        for call in turn.tool_calls:
            found.update(HANDLE_PATTERN.findall(json.dumps(call.args, default=str)))
            found.update(HANDLE_PATTERN.findall(call.result_content))
    return found


def expected_tool_sequences(assertions: Iterable[Assertion]) -> list[list[str | list[str]]]:
    """Each ``tool_sequence`` assertion's expected order; an unordered group is a sorted list."""
    return [
        [sorted(e) if isinstance(e, frozenset) else e for e in a.expected]
        for a in assertions
        if isinstance(a, ToolSequenceAssertion)
    ]


def _readable(text: str, handles: Mapping[str, str]) -> str:
    return HANDLE_PATTERN.sub(lambda m: handles.get(m.group(0), m.group(0)), text)


def _readable_value(value: Any, handles: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return _readable(value, handles)
    if isinstance(value, list):
        return [_readable_value(v, handles) for v in value]
    if isinstance(value, dict):
        return {k: _readable_value(v, handles) for k, v in value.items()}
    return value


def _shorten(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def _item_label(item: Any) -> str:
    if isinstance(item, str):
        return _shorten(item, 60)
    if not isinstance(item, dict):
        return _shorten(json.dumps(item, default=str), 60)
    parts = [str(item[k]) for k in _LABEL_KEYS if item.get(k)][:1]
    parts += [str(item[k]) for k in _WHEN_KEYS if item.get(k)][:1]
    return _shorten(" ".join(parts), 60) if parts else _shorten(json.dumps(item, default=str), 60)


def result_gist(text: str) -> str:
    """A short gist of one tool result: a JSON list is counted and its first items named, a JSON
    object's lists are counted, and prose keeps its first :data:`RESULT_PREFIX_CHARS` characters
    (a refusal reads in full up to there)."""
    stripped = text.strip()
    if not stripped:
        return ""
    try:
        data = json.loads(stripped)
    except ValueError:
        data = None
    if isinstance(data, list):
        labels = [label for label in (_item_label(x) for x in data[:_GIST_ITEMS]) if label]
        gist = f"{len(data)} result(s)"
        if labels:
            gist += ": " + "; ".join(labels) + ("; …" if len(data) > _GIST_ITEMS else "")
        return gist
    if isinstance(data, dict):
        counts = [f"{k}: {len(v)}" for k, v in data.items() if isinstance(v, list)]
        if counts:
            return "{" + ", ".join(counts) + "} " + _shorten(stripped, RESULT_PREFIX_CHARS)
    return _shorten(stripped, RESULT_PREFIX_CHARS)


def _caller_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)


def _gate_events(turn: TurnTrace, handles: Mapping[str, str]) -> list[dict[str, str]]:
    events: list[dict[str, str]] = []
    for call in turn.tool_calls:
        if not call.name.startswith("hold_"):
            continue
        if call.result_content:
            detail = f"{call.name}: {_shorten(_readable(call.result_content, handles), 300)}"
            events.append({"event": "hold_refused", "detail": detail})
        else:
            events.append({"event": "hold_proposed", "detail": call.name})
    if turn.interrupt_raised is not None:
        events.append({"event": "confirm_interrupt", "detail": turn.interrupt_raised.summary})
    for commit in turn.commits:
        detail = " ".join(p for p in (commit.action, commit.record_ref) if p)
        events.append({"event": "commit", "detail": detail})
    if turn.kind is TurnKind.RESUME:
        if turn.resolved_interrupt and not turn.commits:
            answer = "; ".join(turn.held_call_answers)
            events.append({"event": "released", "detail": _shorten(answer, 300)})
        elif not turn.resolved_interrupt:
            events.append({"event": "unclear", "detail": "the same hold is still open"})
    return events


def _turn_record(
    turn: TurnTrace, handles: Mapping[str, str], failed: list[AssertionResult]
) -> dict[str, Any]:
    passes: dict[int, list[dict[str, Any]]] = {n: [] for n in range(1, turn.agent_passes + 1)}
    for call in turn.tool_calls:
        passes.setdefault(call.agent_pass, []).append(
            {
                "name": call.name,
                "args": _readable_value(dict(call.args), handles),
                "result": result_gist(_readable(call.result_content, handles)),
            }
        )
    return {
        "turn": turn.turn_index,
        "kind": turn.kind.value,
        "caller": _caller_text(turn.caller_input),
        "passes": [{"pass": n, "tool_calls": calls} for n, calls in sorted(passes.items())],
        "gate": _gate_events(turn, handles),
        "reply": turn.assistant_reply,
        **({"shortened": turn.shortened} if turn.shortened is not None else {}),
        **({"prose_ask": turn.prose_ask} if turn.prose_ask is not None else {}),
        **({"options_instead": turn.options_instead} if turn.options_instead is not None else {}),
        "model_calls": turn.model_calls,
        "prompt_tokens": turn.prompt_tokens,
        # The claude_cli connector only (FX-01): absent on any other provider, so their records
        # keep the shape they had.
        **({"cli_num_turns": turn.cli_num_turns} if turn.cli_num_turns else {}),
        **({"connector": turn.connector_notes} if turn.connector_notes else {}),
        **({"error": turn.error} if turn.error else {}),
        "seconds": round(turn.duration_seconds, 3),
        "failed_assertions": [
            {"assertion": type(r.assertion).__name__, "reason": r.reason}
            for r in failed
            if r.diverging_turn == turn.turn_index
        ],
    }


def repetition_transcript(
    trace: RunTrace,
    results: Iterable[AssertionResult],
    *,
    repetition_index: int,
    passed: bool,
    handles: Mapping[str, str],
    diverged_at_turn: int | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """One repetition, turn by turn — the schema in this module's docstring.

    ``results`` is every assertion result of the repetition, both tiers; ``handles`` maps each
    handle the conversation issued to the stub identifier behind it. ``diverged_at_turn`` is the
    turn the script could not run (``ScenarioScriptError``); ``trace`` then holds the turns before
    it.
    """
    failed = [r for r in results if not r.passed]
    return {
        "repetition": repetition_index,
        "passed": passed,
        "diverged_at_turn": diverged_at_turn,
        "tool_sequence": [call.name for turn in trace.turns for call in turn.tool_calls],
        "failures": [
            {
                "assertion": type(r.assertion).__name__,
                "turn": r.diverging_turn,
                "reason": r.reason,
                "subjective": is_subjective(r.assertion),
            }
            for r in failed
        ],
        "turns": [_turn_record(turn, handles, failed) for turn in trace.turns],
        # A model call raised and ended the run (FX-01): an error to re-run, not a verdict.
        **({"error": error} if error else {}),
    }
