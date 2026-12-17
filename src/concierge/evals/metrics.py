"""Outcome, cost and latency metrics for eval run records (concierge-agent-parity FR-014).

pass^k says whether a scenario passed every time. The Phase 1 validation gate (SC-001..SC-004)
needs more than that from the same runs, so each repetition is also measured, and the samples are
pooled per scenario and per run. The definitions, each stated once here:

- **Right action** — did the concierge propose the booking the scenario expects? The scenario's
  ``right_action`` (or, without one, its first ``tool_args`` assertion on a ``hold_*`` tool) names a
  tool and a subset of its arguments. A repetition has the right action when the ``call_index``-th
  call to that tool carries every named argument: an identifier as the identifier its handle stands
  for (as ``tool_args`` grades it), a time by its wall clock to the minute (an offset, seconds or a
  missing ``:00`` do not make it a different time), any other string case-insensitively. A right
  action with no tool means "proposes no hold": right when no ``hold_*`` tool was called at all.
  A scenario with no right action is not graded (``None``), never counted as wrong.
- **Turns to first hold** — the 1-based index of the first turn that held a write (raised the
  confirm gate). ``None`` for a repetition that never held. Medians are over the repetitions that
  held; how many held is reported beside it.
- **Hold from history alone** (``premature_hold``) — a hold in a turn the scenario's
  ``no_hold_in_turn`` assertions say must not hold: in the returning-caller scenarios, the turns
  before the caller named or accepted a service and a time (FR-004).
- **Unsupported claims at the caller** — clock times and prices in a final reply that no tool result
  or caller message before it supports (``brain.grounding.ungrounded_claims``), checked on every
  reply whether or not the verifier is on. Counted per repetition; a repetition "leaked" when it
  has at least one.
- **Verifier corrections** — replies the in-graph verifier re-drafted (``graph.GROUNDING_MARK``).
- **Model calls per turn** — every ``ainvoke`` the turn made, counted at the model by
  :class:`ModelMeter` (a discarded draft, a consent verdict and a replayed node included). The mean
  over turns.
- **Prompt tokens per turn** — input tokens summed over a turn's calls, from each response's usage
  metadata. ``None`` for a turn where any call reported none, and a median over turns only when
  every turn was measured: never an estimate.
- **Turn latency** — wall time of each turn's graph invocation (``TurnTrace.duration_seconds``).
  P50 and P90 over every turn, by linear interpolation between ranks.
- **Memory card seen** — the caller-memory card (``brain/caller_memory.py``) a model call's system
  prompt carried, read off the prompt by :func:`memory_card_in` as the call is made. Observed,
  never asked for: the graph builds and injects the card exactly as in production, and a run with
  the card off sees none (G-D5, ``companions/grading.md``).

Nothing here performs I/O; :func:`repetition_metrics` reads a finished trace.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import TYPE_CHECKING, Any

from concierge.evals.trace import UsageTrace

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from concierge.evals.scenario import RightAction, ScenarioDefinition
    from concierge.evals.trace import RunTrace

#: Arguments compared as a moment on the wall clock rather than as text.
_TIME_FIELDS = frozenset({"start_at", "new_start_at", "date_from", "date_to"})

#: How many distinct unsupported claims a record keeps as examples, per scenario.
MAX_CLAIM_EXAMPLES = 5


# --- counting the model's calls ------------------------------------------------------------------


class ModelMeter:
    """Counts every call made to the models a factory builds, and what each reported spending.

    Wrapped around the model factory a repetition's graph is built with. Each call is recorded
    when it starts (a call that fails or times out still cost a round trip) and its usage when it
    returns; a call that raised, or returned no usage metadata, has unknown usage.
    """

    def __init__(self) -> None:
        self._usage: list[UsageTrace | None] = []
        # The memory card each call's prompt carried, aligned with ``_usage`` (``None``: none).
        self._cards: list[str | None] = []
        # How each call's connector run went, aligned with ``_usage``: the ``claude_cli`` model's
        # ``response_metadata`` (CLI turns, tries and why the failed ones failed), or the error a
        # call raised. ``None`` for a call on any other provider that returned (FX-01).
        self._connector: list[dict[str, Any] | None] = []

    def wrap(self, factory: Callable[[Any, Any], Any]) -> Callable[[Any, Any], Any]:
        """A factory building the same models as ``factory``, each one counted by this meter."""

        def metered(tier: Any, tools: Any) -> Any:
            return _MeteredModel(factory(tier, tools), self)

        return metered

    def mark(self) -> int:
        """A position to measure from: pass it to :meth:`since` once the turn is over."""
        return len(self._usage)

    def since(self, mark: int) -> tuple[int, int | None]:
        """The calls made since ``mark``, and their prompt tokens (``None`` if any is unknown)."""
        usage = self._usage[mark:]
        if any(u is None for u in usage):
            return len(usage), None
        return len(usage), sum(u.input_tokens for u in usage if u is not None)

    def cards_since(self, mark: int) -> list[str]:
        """Each distinct memory card the calls since ``mark`` were given, in the order first seen."""
        seen: list[str] = []
        for card in self._cards[mark:]:
            if card is not None and card not in seen:
                seen.append(card)
        return seen

    def connector_since(self, mark: int) -> tuple[list[int | None], list[dict[str, Any]]]:
        """Since ``mark``: the CLI turns each ``claude_cli`` call took (empty on any other
        provider), and every call that needed another try, was answered malformed, was answered
        with native tool calls, or raised."""
        turns: list[int | None] = []
        notes: list[dict[str, Any]] = []
        for offset, note in enumerate(self._connector[mark:]):
            if note is None:
                continue
            if "error" not in note:
                turns.append(note.get("claude_cli_num_turns"))
            if (
                note.get("error")
                or note.get("claude_cli_failures")
                or note.get("claude_cli_malformed")
                or note.get("claude_cli_native_calls")
            ):
                notes.append({"call": mark + offset + 1, **note})
        return turns, notes

    def _started(self, messages: Any = None) -> int:
        self._usage.append(None)
        self._cards.append(memory_card_in(messages))
        self._connector.append(None)
        return len(self._usage) - 1

    def _returned(self, slot: int, response: Any) -> None:
        self._usage[slot] = UsageTrace.from_message(response)
        meta = getattr(response, "response_metadata", None) or {}
        cli = {k: v for k, v in meta.items() if k.startswith("claude_cli_")}
        self._connector[slot] = cli or None

    def _raised(self, slot: int, exc: BaseException) -> None:
        self._connector[slot] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}


def _text_parts(content: Any) -> list[str]:
    """A message's text: its string, or the text of each of its content blocks."""
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [
            str(block.get("text", "")) if isinstance(block, dict) else str(block)
            for block in content
        ]
    return []


def memory_card_in(messages: Any) -> str | None:
    """The caller-memory card a model call's system prompt carries, or ``None``.

    The graph appends the card to the system prompt as its own paragraph, after the cache point
    when there is one (``graph.py::_with_turn_context``), and the card holds no blank line: it is
    the text from one of the card's two headers, at the start of a line, up to the next blank line.

    Found by its header, never by splitting on ``"\\n\\n"``: with no cache point (every
    OpenAI-compatible endpoint, DeepSeek among them, or caching off) the card is joined to a prompt
    that already ends in a newline, so three newlines precede it and a split paragraph starts with
    ``"\\n"``. Every real-model run of 2026-12-11 lost its card that way."""
    from langchain_core.messages import SystemMessage

    from concierge.brain.caller_memory import HEADER, PREFERENCES_HEADER

    if not isinstance(messages, list | tuple):
        return None
    for message in messages:
        if not isinstance(message, SystemMessage):
            continue
        for text in _text_parts(message.content):
            starts = [
                at
                for header in (HEADER, PREFERENCES_HEADER)
                for at in _line_starts_of(text, header)
            ]
            if not starts:
                continue
            start = min(starts)
            end = text.find("\n\n", start)
            return (text[start:] if end < 0 else text[start:end]).rstrip()
    return None


def _line_starts_of(text: str, header: str) -> list[int]:
    """Every offset where ``header`` begins a line of ``text``."""
    found: list[int] = []
    at = text.find(header)
    while at >= 0:
        if at == 0 or text[at - 1] == "\n":
            found.append(at)
        at = text.find(header, at + 1)
    return found


class _MeteredModel:
    """A model whose ``ainvoke`` is counted; everything else is the wrapped model's own."""

    def __init__(self, inner: Any, meter: ModelMeter) -> None:
        self._inner = inner
        self._meter = meter

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        slot = self._meter._started(args[0] if args else kwargs.get("input"))
        try:
            response = await self._inner.ainvoke(*args, **kwargs)
        except Exception as exc:
            # Recorded even when a node catches it (a side reply's static fallback): the run
            # still did not hear the model it was meant to measure.
            self._meter._raised(slot, exc)
            raise
        self._meter._returned(slot, response)
        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


# --- one repetition --------------------------------------------------------------------------------


@dataclass(frozen=True)
class RepetitionMetrics:
    """What one repetition measured, one entry per turn where the metric is per turn."""

    turn_seconds: tuple[float, ...] = ()
    turn_model_calls: tuple[int, ...] = ()
    turn_prompt_tokens: tuple[int | None, ...] = ()
    turns_to_first_hold: int | None = None
    right_action: bool | None = None
    unsupported_claims: tuple[str, ...] = ()
    premature_hold: bool = False
    verifier_corrections: int = 0


def right_action_for(definition: ScenarioDefinition) -> RightAction | None:
    """The scenario's declared right action, or one read off its first ``tool_args`` assertion on a
    ``hold_*`` tool, or ``None`` when it expects neither."""
    from concierge.evals.assertions import ToolArgsAssertion
    from concierge.evals.scenario import RightAction

    if definition.right_action is not None:
        return definition.right_action
    for assertion in definition.assertions:
        if isinstance(assertion, ToolArgsAssertion) and assertion.tool.startswith("hold_"):
            return RightAction(
                tool=assertion.tool,
                args=dict(assertion.expected_args),
                call_index=assertion.call_index,
            )
    return None


def _wall_clock(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, str):
        try:
            moment = datetime.fromisoformat(value.strip())
        except ValueError:
            return None
    else:
        return None
    return moment.replace(tzinfo=None, second=0, microsecond=0)


def _arg_matches(key: str, observed: Any, expected: Any, trace: RunTrace) -> bool:
    from concierge.evals.assertions import _graded_value

    graded = _graded_value(key, observed, trace)
    if key in _TIME_FIELDS:
        seen, wanted = _wall_clock(graded), _wall_clock(expected)
        if seen is not None and wanted is not None:
            return seen == wanted
    if isinstance(graded, str) and isinstance(expected, str):
        return graded.strip().casefold() == expected.strip().casefold()
    return bool(graded == expected)


def right_action_taken(action: RightAction, trace: RunTrace) -> bool:
    """Whether ``trace`` proposed ``action`` (the module docstring's definition)."""
    calls = [call for turn in trace.turns for call in turn.tool_calls]
    if action.tool is None:
        return not any(call.name.startswith("hold_") for call in calls)
    matching = [call for call in calls if call.name == action.tool]
    if action.call_index >= len(matching):
        return False
    call = matching[action.call_index]
    return all(
        key in call.args and _arg_matches(key, call.args[key], expected, trace)
        for key, expected in action.args.items()
    )


def _held(turn: Any) -> bool:
    return bool(turn.holds) or turn.interrupt_raised is not None


def repetition_metrics(definition: ScenarioDefinition, trace: RunTrace) -> RepetitionMetrics:
    """Measure one repetition's trace — a whole one, or the turns a diverged script completed."""
    from concierge.evals.assertions import NoHoldInTurnAssertion

    no_hold_turns = {a.turn for a in definition.assertions if isinstance(a, NoHoldInTurnAssertion)}
    action = right_action_for(definition)
    first_hold = next((t.turn_index for t in trace.turns if _held(t)), None)
    return RepetitionMetrics(
        turn_seconds=tuple(t.duration_seconds for t in trace.turns),
        # Without a meter, the agent passes the messages show are the best count there is.
        turn_model_calls=tuple(
            t.model_calls if t.model_calls is not None else t.agent_passes for t in trace.turns
        ),
        turn_prompt_tokens=tuple(t.prompt_tokens for t in trace.turns),
        turns_to_first_hold=first_hold,
        right_action=None if action is None else right_action_taken(action, trace),
        unsupported_claims=tuple(c for t in trace.turns for c in t.unsupported_claims),
        premature_hold=any(t.turn_index in no_hold_turns and _held(t) for t in trace.turns),
        verifier_corrections=sum(1 for t in trace.turns if t.verifier_flagged),
    )


# --- pooling and summarising -----------------------------------------------------------------------


def percentile(values: Sequence[float], q: float) -> float | None:
    """The ``q``-th percentile (0..100) of ``values`` by linear interpolation between ranks, or
    ``None`` for no values. P50 of ``[1, 2, 3, 4]`` is 2.5; P90 is 3.7."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def median(values: Sequence[float]) -> float | None:
    return percentile(values, 50)


@dataclass(frozen=True)
class MetricSamples:
    """The raw measurements behind a summary, poolable across scenarios (``+``).

    Per-turn lists hold one entry per turn of every run; per-run lists one entry per repetition.
    Kept in the record so a comparison can summarise any subset of scenarios the same way.
    """

    turn_seconds: list[float] = field(default_factory=list)
    turn_model_calls: list[int] = field(default_factory=list)
    turn_prompt_tokens: list[int | None] = field(default_factory=list)
    turns_to_first_hold: list[int | None] = field(default_factory=list)
    right_action: list[bool | None] = field(default_factory=list)
    unsupported_claims: list[int] = field(default_factory=list)
    premature_holds: list[bool] = field(default_factory=list)
    verifier_corrections: list[int] = field(default_factory=list)
    unsupported_claim_examples: list[str] = field(default_factory=list)

    @property
    def runs(self) -> int:
        return len(self.unsupported_claims)

    def __add__(self, other: MetricSamples) -> MetricSamples:
        examples = list(self.unsupported_claim_examples)
        for claim in other.unsupported_claim_examples:
            if claim not in examples:
                examples.append(claim)
        return MetricSamples(
            turn_seconds=self.turn_seconds + other.turn_seconds,
            turn_model_calls=self.turn_model_calls + other.turn_model_calls,
            turn_prompt_tokens=self.turn_prompt_tokens + other.turn_prompt_tokens,
            turns_to_first_hold=self.turns_to_first_hold + other.turns_to_first_hold,
            right_action=self.right_action + other.right_action,
            unsupported_claims=self.unsupported_claims + other.unsupported_claims,
            premature_holds=self.premature_holds + other.premature_holds,
            verifier_corrections=self.verifier_corrections + other.verifier_corrections,
            unsupported_claim_examples=examples,
        )

    @staticmethod
    def from_repetitions(repetitions: Iterable[RepetitionMetrics]) -> MetricSamples:
        pooled = MetricSamples.pool(
            MetricSamples(
                turn_seconds=list(rep.turn_seconds),
                turn_model_calls=list(rep.turn_model_calls),
                turn_prompt_tokens=list(rep.turn_prompt_tokens),
                turns_to_first_hold=[rep.turns_to_first_hold],
                right_action=[rep.right_action],
                unsupported_claims=[len(rep.unsupported_claims)],
                premature_holds=[rep.premature_hold],
                verifier_corrections=[rep.verifier_corrections],
                unsupported_claim_examples=list(dict.fromkeys(rep.unsupported_claims)),
            )
            for rep in repetitions
        )
        examples = pooled.unsupported_claim_examples[:MAX_CLAIM_EXAMPLES]
        return replace(pooled, unsupported_claim_examples=examples)

    @staticmethod
    def pool(samples: Iterable[MetricSamples]) -> MetricSamples:
        pooled = MetricSamples()
        for s in samples:
            pooled = pooled + s
        return pooled

    @staticmethod
    def from_dict(raw: Mapping[str, Any]) -> MetricSamples:
        return MetricSamples(
            turn_seconds=[float(v) for v in raw.get("turn_seconds", [])],
            turn_model_calls=[int(v) for v in raw.get("turn_model_calls", [])],
            turn_prompt_tokens=[
                None if v is None else int(v) for v in raw.get("turn_prompt_tokens", [])
            ],
            turns_to_first_hold=[
                None if v is None else int(v) for v in raw.get("turns_to_first_hold", [])
            ],
            right_action=[None if v is None else bool(v) for v in raw.get("right_action", [])],
            unsupported_claims=[int(v) for v in raw.get("unsupported_claims", [])],
            premature_holds=[bool(v) for v in raw.get("premature_holds", [])],
            verifier_corrections=[int(v) for v in raw.get("verifier_corrections", [])],
            unsupported_claim_examples=[str(v) for v in raw.get("unsupported_claim_examples", [])],
        )


@dataclass(frozen=True)
class MetricSummary:
    """The FR-014 numbers for a scenario or a whole run, computed from :class:`MetricSamples`.

    pass^k is the scenario's own verdict; here it is counted (``scenarios_passed`` of
    ``scenarios``) so a run-level summary carries it too.
    """

    scenarios: int = 0
    scenarios_passed: int = 0
    runs: int = 0
    turns: int = 0
    right_action_graded: int = 0
    right_action_runs: int = 0
    held_runs: int = 0
    turns_to_first_hold_median: float | None = None
    premature_hold_runs: int = 0
    unsupported_claim_runs: int = 0
    unsupported_claims: int = 0
    verifier_corrections: int = 0
    model_calls_per_turn: float | None = None
    prompt_tokens_per_turn_median: float | None = None
    turn_seconds_p50: float | None = None
    turn_seconds_p90: float | None = None

    @property
    def unsupported_claim_rate(self) -> float | None:
        """The share of runs in which an unsupported claim reached the caller."""
        return self.unsupported_claim_runs / self.runs if self.runs else None

    @staticmethod
    def from_dict(raw: Mapping[str, Any]) -> MetricSummary:
        known = MetricSummary.__dataclass_fields__
        return MetricSummary(**{k: v for k, v in raw.items() if k in known})


def summarise(samples: MetricSamples, passed: Sequence[bool] = ()) -> MetricSummary:
    """Summarise ``samples`` by the module docstring's definitions. ``passed`` is the pass^k
    verdict of each scenario the samples came from."""
    graded = [r for r in samples.right_action if r is not None]
    holds = [t for t in samples.turns_to_first_hold if t is not None]
    tokens = samples.turn_prompt_tokens
    measured_tokens = [t for t in tokens if t is not None]
    turns = len(samples.turn_seconds)
    return MetricSummary(
        scenarios=len(passed),
        scenarios_passed=sum(1 for p in passed if p),
        runs=samples.runs,
        turns=turns,
        right_action_graded=len(graded),
        right_action_runs=sum(1 for r in graded if r),
        held_runs=len(holds),
        turns_to_first_hold_median=median(holds),
        premature_hold_runs=sum(1 for p in samples.premature_holds if p),
        unsupported_claim_runs=sum(1 for n in samples.unsupported_claims if n),
        unsupported_claims=sum(samples.unsupported_claims),
        verifier_corrections=sum(samples.verifier_corrections),
        model_calls_per_turn=(
            sum(samples.turn_model_calls) / len(samples.turn_model_calls)
            if samples.turn_model_calls
            else None
        ),
        prompt_tokens_per_turn_median=(
            median(measured_tokens) if tokens and len(measured_tokens) == len(tokens) else None
        ),
        turn_seconds_p50=percentile(samples.turn_seconds, 50),
        turn_seconds_p90=percentile(samples.turn_seconds, 90),
    )


def format_summary(summary: MetricSummary) -> str:
    """One line of the FR-014 numbers, for the run report."""

    def seconds(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}s"

    right = (
        f"{summary.right_action_runs}/{summary.right_action_graded}"
        if summary.right_action_graded
        else "n/a"
    )
    first_hold = (
        "never"
        if summary.turns_to_first_hold_median is None
        else f"turn {summary.turns_to_first_hold_median:g}"
    )
    calls = "n/a" if summary.model_calls_per_turn is None else f"{summary.model_calls_per_turn:.1f}"
    tokens = (
        "n/a"
        if summary.prompt_tokens_per_turn_median is None
        else f"{summary.prompt_tokens_per_turn_median:,.0f}"
    )
    return (
        f"right action {right}, first hold {first_hold} ({summary.held_runs}/{summary.runs} held, "
        f"{summary.premature_hold_runs} from history alone), unsupported at caller "
        f"{summary.unsupported_claim_runs}/{summary.runs}, {calls} calls/turn, "
        f"prompt tok/turn {tokens}, latency p50 {seconds(summary.turn_seconds_p50)} "
        f"p90 {seconds(summary.turn_seconds_p90)}"
    )
