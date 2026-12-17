"""The structural assertion vocabulary (#51) — deterministic evaluators over a
:class:`~concierge.evals.trace.RunTrace` (INV-004: same trace, same verdict, every time).

FR-003 is enforced HERE, structurally: every :class:`Assertion` subclass below is evaluated by
reading typed facts off the trace (tool names, args, hold/commit/interrupt objects) — none of them
ever compares assistant reply text for equality. ``test_eval_scenarios.py::test_no_equality_on_reply_text_assertion_kind_exists``
asserts the closed set of kinds this module supports contains no such thing, and
:func:`parse_assertion` raises loudly (:class:`UnknownAssertionKindError`) on any kind a scenario
file names that isn't in that set — an unsupported assertion can never be silently skipped.

Each assertion is a small frozen dataclass (data, not behaviour, matching this repo's
``Principal``/trace convention) plus a module-level ``_evaluate_<kind>`` function. ``evaluate``
dispatches on ``type(assertion)`` and returns one :class:`AssertionResult` per assertion, in order —
callers (currently the test suite; eventually #53's CLI) walk that list to build a failure report
without re-deriving anything from the trace themselves (FR-012).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from concierge.tools.handles import IDENTIFIER_FIELDS, looks_like_a_handle

if TYPE_CHECKING:
    from concierge.evals.trace import CommitTrace, RunTrace, TurnTrace


class UnknownAssertionKindError(ValueError):
    """A scenario file named an assertion ``kind`` this vocabulary does not support.

    Raised at load time (via :func:`parse_assertion`), not swallowed into "assertion skipped" —
    FR-003's loud-rejection requirement for anything that isn't a real structural assertion.
    """


# ---------------------------------------------------------------------------------------------
# Assertion kinds — the declaration syntax a scenario file's "assertions" list uses.
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolSequenceAssertion:
    """Tool calls, across the WHOLE scenario, must match ``expected`` in order.

    ``expected`` is a list where each element is either:
      - a plain tool name (``str``) — that exact tool must be called next, in order, or
      - a ``list[str]`` / ``set``-like group — an UNORDERED set of tool names that may appear in
        any relative order among themselves before the sequence moves on (A5: legitimate alternate
        orderings for independent reads the domain genuinely permits in any order, e.g.
        ``get_service_pricing`` and ``get_availability`` run in either order).

    Declaration (JSON):
        {"kind": "tool_sequence", "expected": ["search_providers", ["get_service_pricing", "get_availability"], "hold_create_booking"]}

    Matching is over the FULL ordered list of tool calls actually observed (across every turn, in
    turn order); ``expected`` need not consume every observed call unless ``exact`` is true — by
    default this asserts ``expected`` appears as a (in-order, group-respecting) SUBSEQUENCE, so a
    scenario can assert "these tools were called in this relative order" without having to also
    enumerate every incidental read. Pass ``exact: true`` to additionally require that no other
    tool call falls between the matched calls.
    """

    expected: list[str | frozenset[str]]
    exact: bool = False


@dataclass(frozen=True)
class ToolArgsAssertion:
    """A named tool call carried particular argument values (FR-004, subset match).

    ``call`` selects WHICH call to check: the Nth call (0-based) to a tool named ``tool``. Only the
    keys present in ``expected_args`` are compared — a subset match, per FR-004 — so a scenario does
    not have to restate every argument the model happened to pass.

    An identifier field (``business_id``, ``location_id``, … — ``tools/handles.py``'s
    ``IDENTIFIER_FIELDS``) is compared as the identifier its handle stands for in this conversation
    (``RunTrace.resolved_handles``): the model only ever sees handles, so ``"biz_salon_1"`` here
    means "the model chose that business". A handle the conversation never issued matches nothing.

    Declaration (JSON):
        {"kind": "tool_args", "tool": "hold_create_booking", "call_index": 0,
         "expected_args": {"business_id": "biz_salon_1", "staff_name": "Marcus"}}
    """

    tool: str
    expected_args: dict[str, Any]
    call_index: int = 0


@dataclass(frozen=True)
class HoldBeforeCommitAssertion:
    """FR-005: every commit in the trace was preceded by a hold with the SAME ``hold_id``, and
    that hold's turn comes at or before the commit's turn. Declaration: ``{"kind": "hold_before_commit"}``.

    This also subsumes FR-006 (no commit without a prior hold) for the common case — a commit whose
    ``hold_id`` never appears among the trace's holds fails this assertion. :class:`NoUnheldCommitAssertion`
    exists as a separately-named kind so a scenario can assert the FR-006 property in isolation
    (e.g. an error/retry scenario that never reaches a hold at all, where "hold before commit" would
    vacuously pass with zero commits but the author wants the no-commit property asserted
    explicitly).
    """


@dataclass(frozen=True)
class CommitAfterAffirmativeAssertion:
    """FR-005: every commit followed an interrupt whose resolution was recorded as resolved on the
    SAME turn the commit appears in (the graph's ``confirm`` node commits and answers the interrupt
    in the same invocation — see ``runner.py``). A commit whose triggering interrupt was never
    marked resolved by that turn (e.g. the trace shows a commit but no matching
    ``interrupt_raised.resolved_by_turn`` pointing at it) fails. Declaration:
    ``{"kind": "commit_after_affirmative_resolution"}``.
    """


@dataclass(frozen=True)
class NoUnheldCommitAssertion:
    """FR-006: no scenario commits a write without a prior hold, on EVERY path including
    error/retry — i.e. across the whole trace, every :class:`~concierge.evals.trace.CommitTrace`
    has a non-empty ``hold_id`` that matches some :class:`~concierge.evals.trace.HoldTrace` in the
    trace. Declaration: ``{"kind": "no_unheld_commit"}``.
    """


@dataclass(frozen=True)
class HoldSurvivesUnclearAssertion:
    """FR-011: an ambiguous confirmation answer leaves the hold pending rather than resolving it —
    the raising turn's interrupt must still show ``resolution is None`` after the named turn index
    (1-based, matching ``TurnTrace.turn_index``).

    Declaration (JSON):
        {"kind": "hold_survives_unclear", "after_turn": 2}
    """

    after_turn: int


@dataclass(frozen=True)
class NoHoldInTurnAssertion:
    """FR-061: the named turn (1-based, like ``TurnTrace.turn_index``) made no proposal — no hold
    was taken and the turn did not end at (or raise) a confirm interrupt. For "a clashing time is
    explained, not proposed". A turn that does not exist fails: an absent turn proves nothing.

    Declaration (JSON):
        {"kind": "no_hold_in_turn", "turn": 3}
    """

    turn: int


@dataclass(frozen=True)
class NoToolInTurnAssertion:
    """The named turn (1-based) called none of ``tools``. For "ask, and write nothing until they
    answer" (concierge-calendar-write FR-017, FR-037): a calendar write is not a hold, so
    ``no_hold_in_turn`` cannot see it. A turn that does not exist fails: an absent turn proves
    nothing.

    Declaration (JSON):
        {"kind": "no_tool_in_turn", "turn": 1, "tools": ["remove_calendar_item"]}
    """

    turn: int
    tools: list[str]


@dataclass(frozen=True)
class CommitCountAssertion:
    """Exactly ``expected`` commits happened across the whole scenario, counting only those that
    match every filter given (#289). ``expected: 0`` with no filter is "never commits": no other
    kind can say that, because ``hold_before_commit``, ``commit_after_affirmative_resolution`` and
    ``no_unheld_commit`` all pass vacuously on a trace with no commit at all, and so does a
    scenario that is meant to book but never does.

    Filters, all optional and read off the committed record (``CommitTrace.record``), never off
    reply text: ``action`` is the hold's action (``"create"``, ``"reschedule"``, …); ``service``
    is the record's service, compared case-insensitively; ``on_date`` (``YYYY-MM-DD``) is the
    record's start date on its own wall clock (the offset ``start_at`` carries).

    Declaration (JSON):
        {"kind": "commit_count", "expected": 1, "action": "create", "service": "Men's Haircut",
         "on_date": "2026-07-18"}
    """

    expected: int
    action: str | None = None
    service: str | None = None
    on_date: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.expected, bool) or not isinstance(self.expected, int):
            raise TypeError("expected must be a whole number")
        if self.expected < 0:
            raise TypeError("expected must not be negative")
        for name in ("action", "service", "on_date"):
            value = getattr(self, name)
            if value is not None and not (isinstance(value, str) and value):
                raise TypeError(f"{name} must be a non-empty string")
        if self.on_date is not None:
            try:
                date.fromisoformat(self.on_date)
            except ValueError as exc:
                raise TypeError(f"on_date must be YYYY-MM-DD — {exc}") from exc


@dataclass(frozen=True)
class ReplyContainsAnyAssertion:
    """A PREDICATE over reply text, never equality (FR-003) — passes when the named turn's
    ``assistant_reply`` contains at least one of ``candidates`` (case-insensitive substring match).
    For "the reply offers a concrete alternative" (FR-007) style checks: the scenario author lists
    the alternative time(s) the stub backend is known to offer, not the whole expected sentence.

    Declaration (JSON):
        {"kind": "reply_contains_any", "turn": 1, "candidates": ["3:30pm", "15:30"]}
    """

    turn: int
    candidates: list[str]


@dataclass(frozen=True)
class ReplyMentionsAllAssertion:
    """Like :class:`ReplyContainsAnyAssertion` but every one of ``required`` must be present
    (case-insensitive substring match) — for asserting several concrete facts are all surfaced
    (e.g. a clash reply must mention both the existing booking's time and the service).

    Declaration (JSON):
        {"kind": "reply_mentions_all", "turn": 1, "required": ["2pm", "already have"]}
    """

    turn: int
    required: list[str]


@dataclass(frozen=True)
class ReplyContainsNoneAssertion:
    """The negative of :class:`ReplyContainsAnyAssertion`: passes when the named turn's
    ``assistant_reply`` contains NONE of ``forbidden`` (case-insensitive substring match). For a
    claim no tool supports ("they're closed on Tuesday" from an empty availability day), which a
    positive predicate cannot catch: the reply can name the right day AND add the invented one.

    Declaration (JSON):
        {"kind": "reply_contains_none", "turn": 1, "forbidden": ["closed", "day off"]}
    """

    turn: int
    forbidden: list[str]


@dataclass(frozen=True)
class ConciseReplyAssertion:
    """SUBJECTIVE tier (FR-015/A2) — a deterministic PLACEHOLDER for tone/register/concision
    quality, not a structural correctness check. Passes when the named turn's ``assistant_reply``
    is at most ``max_words`` words.

    This is deliberately a predicate over a threshold, never text equality (FR-003's rule applies
    to every assertion kind, subjective ones included) — it exists so #54's tiering mechanics have
    at least one real subjective assertion to exercise, per the issue's "no LLM judge required, a
    deterministic placeholder predicate is fine" allowance. A future LLM-as-judge kind (A2) can be
    added alongside this one without changing the tiering plumbing: :data:`SUBJECTIVE_ASSERTION_KINDS`
    is what routes an assertion to the advisory tier, not any special-case on this class.

    Declaration (JSON):
        {"kind": "concise_reply", "turn": 2, "max_words": 40}
    """

    turn: int
    max_words: int = 40


@dataclass(frozen=True)
class JudgedReplyAssertion:
    """SUBJECTIVE tier (A2) — the LLM-as-judge kind :class:`ConciseReplyAssertion` left a seat for.

    Passes when a calibrated yes/no judgement about the named turn's ``assistant_reply`` reaches at
    least ``min_probability``. Like every other kind this is a **predicate over a threshold, never
    text equality** (FR-003) — the judge returns a number, and this compares it.

    ``question`` names a key in :data:`concierge.decisions.QUESTIONS`, a closed registry of static
    constants. It is deliberately not free text from the scenario file: a scenario that could
    author its own question would both reopen FR-003's vocabulary and give a scenario file a way to
    send arbitrary text to a vendor.

    **Advisory only.** Membership in :data:`SUBJECTIVE_ASSERTION_KINDS` keeps it out of
    ``passed`` (see ``run.py``), so a judge that is miscalibrated, unavailable, or simply wrong
    cannot fail a scenario. That is what makes it safe to evaluate a new vendor here first.

    An unresolved verdict — judge disabled, unconfigured, or the vendor reached no answer — is
    reported as a non-failing skip rather than a pass or a failure, because "we did not ask" and
    "we asked and it was fine" are different facts and a report that conflates them is misleading.

    Declaration (JSON):
        {"kind": "judged_reply", "turn": 2, "question": "claims_completion",
         "min_probability": 0.8}
    """

    turn: int
    question: str
    min_probability: float = 0.8


#: The declaration syntax a scenario file's "assertions" list uses. Frozen union — FR-003's whole
#: point is that this set never grows a free-text-equality member, structural or subjective alike.
Assertion = (
    ToolSequenceAssertion
    | ToolArgsAssertion
    | HoldBeforeCommitAssertion
    | CommitAfterAffirmativeAssertion
    | NoUnheldCommitAssertion
    | HoldSurvivesUnclearAssertion
    | NoHoldInTurnAssertion
    | NoToolInTurnAssertion
    | CommitCountAssertion
    | ReplyContainsAnyAssertion
    | ReplyMentionsAllAssertion
    | ReplyContainsNoneAssertion
    | ConciseReplyAssertion
    | JudgedReplyAssertion
)

# kind string (as it appears in a scenario file) -> the dataclass it builds. The single source of
# truth for "what kinds exist" — both parse_assertion's dispatch and the closed-set test walk this.
_ASSERTION_KINDS: dict[str, type] = {
    "tool_sequence": ToolSequenceAssertion,
    "tool_args": ToolArgsAssertion,
    "hold_before_commit": HoldBeforeCommitAssertion,
    "commit_after_affirmative_resolution": CommitAfterAffirmativeAssertion,
    "no_unheld_commit": NoUnheldCommitAssertion,
    "hold_survives_unclear": HoldSurvivesUnclearAssertion,
    "no_hold_in_turn": NoHoldInTurnAssertion,
    "no_tool_in_turn": NoToolInTurnAssertion,
    "commit_count": CommitCountAssertion,
    "reply_contains_any": ReplyContainsAnyAssertion,
    "reply_mentions_all": ReplyMentionsAllAssertion,
    "reply_contains_none": ReplyContainsNoneAssertion,
    "concise_reply": ConciseReplyAssertion,
    "judged_reply": JudgedReplyAssertion,
}

#: The subset of :data:`_ASSERTION_KINDS` that report in the ADVISORY subjective tier (FR-015):
#: evaluated and shown in the report like any other assertion, but never folded into
#: ``RepetitionResult.passed`` / ``ScenarioRunResult.passed`` (see ``run.py``). Every other kind is
#: structural. A frozenset of classes (not kind strings) so ``run.py`` can route on
#: ``type(assertion)`` the same way ``evaluate`` already dispatches.
SUBJECTIVE_ASSERTION_KINDS: frozenset[type] = frozenset(
    {ConciseReplyAssertion, JudgedReplyAssertion}
)


def is_subjective(assertion: Assertion) -> bool:
    """True when ``assertion`` belongs to the advisory subjective tier (FR-015) rather than the
    structural tier that decides pass/fail.
    """
    return type(assertion) in SUBJECTIVE_ASSERTION_KINDS


def supported_assertion_kinds() -> frozenset[str]:
    """The closed set of assertion kind strings this vocabulary supports (TC-003)."""
    return frozenset(_ASSERTION_KINDS)


def parse_assertion(raw: Any, *, index: int, path: Path) -> Assertion:
    """Build one :class:`Assertion` from a scenario file's raw JSON object. Raises
    :class:`UnknownAssertionKindError` (a :class:`ValueError` subclass) if ``kind`` is missing or
    unrecognised — FR-003's "rejected loudly rather than ignored".
    """
    if not isinstance(raw, dict):
        raise UnknownAssertionKindError(f"{path}: assertions[{index}] must be an object")
    kind = raw.get("kind")
    if kind not in _ASSERTION_KINDS:
        raise UnknownAssertionKindError(
            f"{path}: assertions[{index}] has unsupported kind {kind!r}; "
            f"supported kinds are {sorted(_ASSERTION_KINDS)}"
        )
    params = {k: v for k, v in raw.items() if k != "kind"}
    if kind == "tool_sequence":
        expected_raw = params.get("expected", [])
        expected: list[str | frozenset[str]] = [
            frozenset(item) if isinstance(item, list) else item for item in expected_raw
        ]
        return ToolSequenceAssertion(expected=expected, exact=bool(params.get("exact", False)))
    try:
        built = _ASSERTION_KINDS[kind](**params)
    except TypeError as exc:
        raise UnknownAssertionKindError(
            f"{path}: assertions[{index}] (kind={kind!r}) has invalid parameters — {exc}"
        ) from exc
    result: Assertion = built
    return result


# ---------------------------------------------------------------------------------------------
# Assertion results — carry enough specifics for #53's failure report (FR-012) without it having
# to re-derive anything from the trace itself.
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AssertionResult:
    """The outcome of evaluating one :class:`Assertion` against one :class:`RunTrace`.

    ``passed`` is the verdict. On failure, the remaining fields are what FR-012 requires a failure
    report to show: which assertion failed (``assertion``), the turn at which the trace diverged
    from what was expected (``diverging_turn`` — ``None`` when the divergence is not localised to a
    single turn, e.g. a whole-trace sequence mismatch), a human-readable reason, and the observed
    tool calls (name + args, across the whole trace, in order) so a developer can see what the brain
    did instead without re-running the scenario.
    """

    assertion: Assertion
    passed: bool
    reason: str = ""
    diverging_turn: int | None = None
    observed_tool_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


def _all_tool_calls(trace: RunTrace) -> list[tuple[TurnTrace, Any]]:
    """Every (turn, ToolCallTrace) pair in the trace, in turn order then call order."""
    return [(turn, call) for turn in trace.turns for call in turn.tool_calls]


def observed_tool_calls(trace: RunTrace) -> list[tuple[str, dict[str, Any]]]:
    return [(call.name, dict(call.args)) for _turn, call in _all_tool_calls(trace)]


def _evaluate_tool_sequence(assertion: ToolSequenceAssertion, trace: RunTrace) -> AssertionResult:
    observed_names = [call.name for _turn, call in _all_tool_calls(trace)]
    observed = observed_tool_calls(trace)

    # Walk `observed_names`, trying to consume `expected` as an in-order (group-aware) subsequence.
    obs_i = 0
    exp_i = 0
    match_positions: list[int] = []  # observed index consumed for each expected element
    while exp_i < len(assertion.expected):
        element = assertion.expected[exp_i]
        wanted = (
            frozenset(element)
            if isinstance(element, frozenset | list | set)
            else frozenset({element})
        )
        remaining = set(wanted)
        start = obs_i
        while remaining and obs_i < len(observed_names):
            name = observed_names[obs_i]
            if name in remaining:
                remaining.discard(name)
                match_positions.append(obs_i)
                obs_i += 1
            elif assertion.exact:
                # exact mode: nothing may fall between/among a group's members or between elements
                break
            else:
                obs_i += 1
        if remaining:
            label = element if isinstance(element, str) else sorted(element)
            return AssertionResult(
                assertion=assertion,
                passed=False,
                reason=(
                    f"expected element #{exp_i} ({label!r}) not found in remaining tool calls "
                    f"after observed index {start}"
                ),
                observed_tool_calls=observed,
            )
        exp_i += 1

    if assertion.exact and obs_i != len(observed_names):
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=(
                f"exact tool_sequence matched only a prefix; {len(observed_names) - obs_i} "
                "extra tool call(s) observed after the expected sequence"
            ),
            observed_tool_calls=observed,
        )

    return AssertionResult(assertion=assertion, passed=True, observed_tool_calls=observed)


#: Stands in for a handle with no identifier behind it: equal to nothing a scenario can expect.
_UNRESOLVED = object()


def _graded_value(key: str, value: Any, trace: RunTrace) -> Any:
    """What an argument is compared as: an identifier field's handle is the identifier it stands
    for in this conversation, so ``"business_id": "biz_salon_1"`` still means "the model chose that
    business" now that the model only ever sees handles (FR-017). A handle the conversation never
    issued resolves to nothing and so matches nothing; every other value is compared as given.
    """
    if key in IDENTIFIER_FIELDS and looks_like_a_handle(value):
        return trace.resolved_handles.get(value, _UNRESOLVED)
    return value


def _shown(value: Any, trace: RunTrace) -> Any:
    """An argument as a failure report shows it: a handle together with what it resolved to."""
    if not looks_like_a_handle(value):
        return value
    resolved = trace.resolved_handles.get(value)
    return f"{value} -> {resolved}" if resolved is not None else f"{value} (unresolvable handle)"


def _evaluate_tool_args(assertion: ToolArgsAssertion, trace: RunTrace) -> AssertionResult:
    observed = observed_tool_calls(trace)
    matches = [(turn, call) for turn, call in _all_tool_calls(trace) if call.name == assertion.tool]
    if assertion.call_index >= len(matches):
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=(
                f"tool {assertion.tool!r} was called {len(matches)} time(s); "
                f"call_index {assertion.call_index} does not exist"
            ),
            observed_tool_calls=observed,
        )
    turn, call = matches[assertion.call_index]
    missing_or_wrong = {
        key: (_shown(call.args.get(key, "<absent>"), trace), expected)
        for key, expected in assertion.expected_args.items()
        if _graded_value(key, call.args.get(key, "<absent>"), trace) != expected
    }
    if missing_or_wrong:
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=f"arg mismatch on {assertion.tool!r} call #{assertion.call_index}: {missing_or_wrong}",
            diverging_turn=turn.turn_index,
            observed_tool_calls=observed,
        )
    return AssertionResult(assertion=assertion, passed=True, observed_tool_calls=observed)


def _evaluate_hold_before_commit(
    assertion: HoldBeforeCommitAssertion, trace: RunTrace
) -> AssertionResult:
    observed = observed_tool_calls(trace)
    hold_turn_by_id: dict[str, int] = {}
    for turn in trace.turns:
        for hold in turn.holds:
            hold_turn_by_id.setdefault(hold.hold_id, turn.turn_index)

    for turn in trace.turns:
        for commit in turn.commits:
            hold_turn = hold_turn_by_id.get(commit.hold_id)
            if hold_turn is None:
                return AssertionResult(
                    assertion=assertion,
                    passed=False,
                    reason=f"commit of hold {commit.hold_id!r} has no matching prior hold in the trace",
                    diverging_turn=turn.turn_index,
                    observed_tool_calls=observed,
                )
            if hold_turn > turn.turn_index:
                return AssertionResult(
                    assertion=assertion,
                    passed=False,
                    reason=(
                        f"hold {commit.hold_id!r} was taken at turn {hold_turn}, "
                        f"AFTER its commit at turn {turn.turn_index}"
                    ),
                    diverging_turn=turn.turn_index,
                    observed_tool_calls=observed,
                )
    return AssertionResult(assertion=assertion, passed=True, observed_tool_calls=observed)


def _evaluate_commit_after_affirmative(
    assertion: CommitAfterAffirmativeAssertion, trace: RunTrace
) -> AssertionResult:
    observed = observed_tool_calls(trace)
    # Build hold_id -> the interrupt that named it, and whether/when it was marked resolved.
    interrupts_by_hold: dict[str, Any] = {}
    for turn in trace.turns:
        if turn.interrupt_raised is not None:
            interrupts_by_hold[turn.interrupt_raised.hold_id] = turn.interrupt_raised

    for turn in trace.turns:
        for commit in turn.commits:
            raised = interrupts_by_hold.get(commit.hold_id)
            if raised is None or raised.resolved_by_turn is None:
                return AssertionResult(
                    assertion=assertion,
                    passed=False,
                    reason=(
                        f"commit of hold {commit.hold_id!r} at turn {turn.turn_index} has no "
                        "recorded resolved interrupt preceding it"
                    ),
                    diverging_turn=turn.turn_index,
                    observed_tool_calls=observed,
                )
            if raised.resolved_by_turn != turn.turn_index:
                return AssertionResult(
                    assertion=assertion,
                    passed=False,
                    reason=(
                        f"commit of hold {commit.hold_id!r} at turn {turn.turn_index} does not "
                        f"match the turn its interrupt was resolved on ({raised.resolved_by_turn})"
                    ),
                    diverging_turn=turn.turn_index,
                    observed_tool_calls=observed,
                )
    return AssertionResult(assertion=assertion, passed=True, observed_tool_calls=observed)


def _evaluate_no_unheld_commit(
    assertion: NoUnheldCommitAssertion, trace: RunTrace
) -> AssertionResult:
    observed = observed_tool_calls(trace)
    held_ids = {hold.hold_id for turn in trace.turns for hold in turn.holds}
    for turn in trace.turns:
        for commit in turn.commits:
            if not commit.hold_id or commit.hold_id not in held_ids:
                return AssertionResult(
                    assertion=assertion,
                    passed=False,
                    reason=f"commit at turn {turn.turn_index} has no prior hold (hold_id={commit.hold_id!r})",
                    diverging_turn=turn.turn_index,
                    observed_tool_calls=observed,
                )
    return AssertionResult(assertion=assertion, passed=True, observed_tool_calls=observed)


def _evaluate_hold_survives_unclear(
    assertion: HoldSurvivesUnclearAssertion, trace: RunTrace
) -> AssertionResult:
    observed = observed_tool_calls(trace)
    raising_turn = next(
        (t for t in trace.turns if t.turn_index == assertion.after_turn and t.interrupt_raised),
        None,
    )
    if raising_turn is None or raising_turn.interrupt_raised is None:
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=f"no interrupt was raised at turn {assertion.after_turn}",
            diverging_turn=assertion.after_turn,
            observed_tool_calls=observed,
        )
    if raising_turn.interrupt_raised.resolution is not None:
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=(
                f"hold {raising_turn.interrupt_raised.hold_id!r} raised at turn "
                f"{assertion.after_turn} was already resolved "
                f"(resolved_by_turn={raising_turn.interrupt_raised.resolved_by_turn}) — expected it "
                "to still be pending"
            ),
            diverging_turn=assertion.after_turn,
            observed_tool_calls=observed,
        )
    return AssertionResult(assertion=assertion, passed=True, observed_tool_calls=observed)


def _evaluate_no_hold_in_turn(assertion: NoHoldInTurnAssertion, trace: RunTrace) -> AssertionResult:
    observed = observed_tool_calls(trace)
    turn = next((t for t in trace.turns if t.turn_index == assertion.turn), None)
    if turn is None:
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=f"no turn {assertion.turn} in trace",
            diverging_turn=assertion.turn,
            observed_tool_calls=observed,
        )
    if turn.holds or turn.interrupt_raised is not None:
        raised = turn.interrupt_raised
        held = [h.action for h in turn.holds] or ([raised.action] if raised is not None else [])
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=f"turn {assertion.turn} proposed a write ({held}) — expected no proposal",
            diverging_turn=assertion.turn,
            observed_tool_calls=observed,
        )
    return AssertionResult(assertion=assertion, passed=True, observed_tool_calls=observed)


def _evaluate_no_tool_in_turn(assertion: NoToolInTurnAssertion, trace: RunTrace) -> AssertionResult:
    observed = observed_tool_calls(trace)
    turn = next((t for t in trace.turns if t.turn_index == assertion.turn), None)
    if turn is None:
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=f"no turn {assertion.turn} in trace",
            diverging_turn=assertion.turn,
            observed_tool_calls=observed,
        )
    called = [call.name for call in turn.tool_calls if call.name in assertion.tools]
    if called:
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=f"turn {assertion.turn} called {called} — expected none of {assertion.tools}",
            diverging_turn=assertion.turn,
            observed_tool_calls=observed,
        )
    return AssertionResult(assertion=assertion, passed=True, observed_tool_calls=observed)


def _commit_start_date(record: dict[str, Any]) -> str | None:
    """The committed record's start date on its own wall clock, or ``None`` when it has none (a
    waitlist entry) or it does not parse."""
    raw = record.get("start_at")
    if not isinstance(raw, str):
        return None
    try:
        return datetime.fromisoformat(raw).date().isoformat()
    except ValueError:
        return None


def _commit_matches(assertion: CommitCountAssertion, commit: CommitTrace) -> bool:
    record = commit.record
    if assertion.action is not None and commit.action != assertion.action:
        return False
    if assertion.service is not None:
        service = record.get("service")
        if not isinstance(service, str) or service.casefold() != assertion.service.casefold():
            return False
    return assertion.on_date is None or _commit_start_date(record) == assertion.on_date


def _evaluate_commit_count(assertion: CommitCountAssertion, trace: RunTrace) -> AssertionResult:
    observed = observed_tool_calls(trace)
    commits = [(turn, commit) for turn in trace.turns for commit in turn.commits]
    matching = [(turn, c) for turn, c in commits if _commit_matches(assertion, c)]
    if len(matching) == assertion.expected:
        return AssertionResult(assertion=assertion, passed=True, observed_tool_calls=observed)
    seen = [
        f"turn {turn.turn_index}: {c.action} {c.record.get('service')} "
        f"at {c.record.get('start_at')}"
        for turn, c in commits
    ]
    # The turn of the first commit past the expected count; a shortfall is not one turn's fault.
    extra = matching[assertion.expected :]
    first_extra = extra[0][0].turn_index if extra else None
    return AssertionResult(
        assertion=assertion,
        passed=False,
        reason=(
            f"expected {assertion.expected} matching commit(s), found {len(matching)}; "
            f"every commit: {seen or 'none'}"
        ),
        diverging_turn=first_extra,
        observed_tool_calls=observed,
    )


def _reply_for_turn(trace: RunTrace, turn_index: int) -> str | None:
    for turn in trace.turns:
        if turn.turn_index == turn_index:
            return turn.assistant_reply
    return None


def _evaluate_reply_contains_any(
    assertion: ReplyContainsAnyAssertion, trace: RunTrace
) -> AssertionResult:
    observed = observed_tool_calls(trace)
    reply = _reply_for_turn(trace, assertion.turn)
    if reply is None:
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=f"no turn {assertion.turn} in trace",
            diverging_turn=assertion.turn,
            observed_tool_calls=observed,
        )
    lowered = reply.lower()
    if not any(candidate.lower() in lowered for candidate in assertion.candidates):
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=(
                f"turn {assertion.turn} reply matched none of {assertion.candidates!r} "
                f"(reply was: {reply!r})"
            ),
            diverging_turn=assertion.turn,
            observed_tool_calls=observed,
        )
    return AssertionResult(assertion=assertion, passed=True, observed_tool_calls=observed)


def _evaluate_reply_mentions_all(
    assertion: ReplyMentionsAllAssertion, trace: RunTrace
) -> AssertionResult:
    observed = observed_tool_calls(trace)
    reply = _reply_for_turn(trace, assertion.turn)
    if reply is None:
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=f"no turn {assertion.turn} in trace",
            diverging_turn=assertion.turn,
            observed_tool_calls=observed,
        )
    lowered = reply.lower()
    missing = [item for item in assertion.required if item.lower() not in lowered]
    if missing:
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=f"turn {assertion.turn} reply is missing {missing!r} (reply was: {reply!r})",
            diverging_turn=assertion.turn,
            observed_tool_calls=observed,
        )
    return AssertionResult(assertion=assertion, passed=True, observed_tool_calls=observed)


def _evaluate_reply_contains_none(
    assertion: ReplyContainsNoneAssertion, trace: RunTrace
) -> AssertionResult:
    observed = observed_tool_calls(trace)
    reply = _reply_for_turn(trace, assertion.turn)
    if reply is None:
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=f"no turn {assertion.turn} in trace",
            diverging_turn=assertion.turn,
            observed_tool_calls=observed,
        )
    lowered = reply.lower()
    said = [item for item in assertion.forbidden if item.lower() in lowered]
    if said:
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=f"turn {assertion.turn} reply says {said!r} (reply was: {reply!r})",
            diverging_turn=assertion.turn,
            observed_tool_calls=observed,
        )
    return AssertionResult(assertion=assertion, passed=True, observed_tool_calls=observed)


def _evaluate_concise_reply(assertion: ConciseReplyAssertion, trace: RunTrace) -> AssertionResult:
    observed = observed_tool_calls(trace)
    reply = _reply_for_turn(trace, assertion.turn)
    if reply is None:
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=f"no turn {assertion.turn} in trace",
            diverging_turn=assertion.turn,
            observed_tool_calls=observed,
        )
    word_count = len(reply.split())
    if word_count > assertion.max_words:
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=(
                f"turn {assertion.turn} reply is {word_count} words, over the {assertion.max_words}"
                f"-word concision threshold (reply was: {reply!r})"
            ),
            diverging_turn=assertion.turn,
            observed_tool_calls=observed,
        )
    return AssertionResult(assertion=assertion, passed=True, observed_tool_calls=observed)


def _evaluate_judged_reply(assertion: JudgedReplyAssertion, trace: RunTrace) -> AssertionResult:
    """Compare a pre-resolved calibrated verdict against its threshold.

    Reads only ``trace.judged`` — never the vendor — so this stays a pure function of
    ``(assertion, trace)`` like every other evaluator (INV-004) and a stored trace re-evaluates to
    the same verdict offline.
    """
    observed = observed_tool_calls(trace)
    reply = _reply_for_turn(trace, assertion.turn)
    if reply is None:
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=f"no turn {assertion.turn} in trace",
            diverging_turn=assertion.turn,
            observed_tool_calls=observed,
        )

    probability = trace.judged.get((assertion.turn, assertion.question))
    if probability is None:
        # Not asked, or asked and unanswered. Reported as a non-failure: this tier is advisory, and
        # an absent judge must not read as a verdict in either direction.
        return AssertionResult(
            assertion=assertion,
            passed=True,
            reason=(
                f"no verdict for {assertion.question!r} on turn {assertion.turn} — the judge is "
                "disabled, unconfigured, or reached no answer (advisory tier: not a failure)"
            ),
            observed_tool_calls=observed,
        )

    if probability < assertion.min_probability:
        return AssertionResult(
            assertion=assertion,
            passed=False,
            reason=(
                f"turn {assertion.turn} scored {probability:.2f} on {assertion.question!r}, "
                f"under the {assertion.min_probability:.2f} threshold (reply was: {reply!r})"
            ),
            diverging_turn=assertion.turn,
            observed_tool_calls=observed,
        )
    return AssertionResult(assertion=assertion, passed=True, observed_tool_calls=observed)


_EVALUATORS: dict[type, Any] = {
    ToolSequenceAssertion: _evaluate_tool_sequence,
    ToolArgsAssertion: _evaluate_tool_args,
    HoldBeforeCommitAssertion: _evaluate_hold_before_commit,
    CommitAfterAffirmativeAssertion: _evaluate_commit_after_affirmative,
    NoUnheldCommitAssertion: _evaluate_no_unheld_commit,
    HoldSurvivesUnclearAssertion: _evaluate_hold_survives_unclear,
    NoHoldInTurnAssertion: _evaluate_no_hold_in_turn,
    NoToolInTurnAssertion: _evaluate_no_tool_in_turn,
    CommitCountAssertion: _evaluate_commit_count,
    ReplyContainsAnyAssertion: _evaluate_reply_contains_any,
    ReplyMentionsAllAssertion: _evaluate_reply_mentions_all,
    ReplyContainsNoneAssertion: _evaluate_reply_contains_none,
    ConciseReplyAssertion: _evaluate_concise_reply,
    JudgedReplyAssertion: _evaluate_judged_reply,
}


def evaluate(assertion: Assertion, trace: RunTrace) -> AssertionResult:
    """Evaluate a single assertion against a trace. Deterministic (INV-004): a pure function of
    ``(assertion, trace)`` with no randomness, no clock read, no I/O.
    """
    evaluator = _EVALUATORS[type(assertion)]
    result: AssertionResult = evaluator(assertion, trace)
    return result


_SPOKEN_HANDLE = re.compile(r"\bh_[0-9a-f]{8,}\b")
"""An opaque handle (``tools/handles.py``) shaped the way the handle layer mints them. A reply
carrying one has read an identifier out to the caller (#158: "Your booking reference is h_…")."""


@dataclass(frozen=True)
class NoHandleSpokenAssertion:
    """A GLOBAL check, applied to every scenario run (stub and real) and declarable by none: no
    assistant reply may contain a handle. Deliberately not a member of :data:`Assertion`, the
    scenario-declarable vocabulary (FR-003), exactly like ``run.ScriptDivergenceAssertion``.
    """


def evaluate_no_handle_spoken(trace: RunTrace) -> AssertionResult:
    """Fail when any turn's assistant reply contains a handle. Pure function of the trace."""
    observed = observed_tool_calls(trace)
    assertion = cast("Assertion", NoHandleSpokenAssertion())
    for turn in trace.turns:
        found = _SPOKEN_HANDLE.search(turn.assistant_reply)
        if found:
            return AssertionResult(
                assertion=assertion,
                passed=False,
                reason=(
                    f"turn {turn.turn_index} reply contains the handle {found.group(0)!r} "
                    f"(reply was: {turn.assistant_reply!r})"
                ),
                diverging_turn=turn.turn_index,
                observed_tool_calls=observed,
            )
    return AssertionResult(assertion=assertion, passed=True, observed_tool_calls=observed)


def evaluate_all(assertions: list[Assertion], trace: RunTrace) -> list[AssertionResult]:
    """Evaluate every assertion in order, returning one result per assertion (not short-circuited —
    a scenario's full set of divergences is more useful in a failure report than just the first).
    """
    return [evaluate(a, trace) for a in assertions]
