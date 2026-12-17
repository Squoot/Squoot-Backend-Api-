"""The run entrypoint (#53) — a single local command that runs the golden set (or one named
scenario) against the graph the model is already configured for, ``k`` times per scenario, and
reports ``pass^k`` verdicts.

Invocation (FR-013/SC-002, documented here as the canonical form):

    uv run python -m concierge.evals --repetitions 5
    uv run python -m concierge.evals --repetitions 5 --scenario happy_booking

``--repetitions/-k`` is REQUIRED (FR-019/SC-011) — argparse enforces this natively (no default
supplied), so an omitted flag is refused with argparse's own usage error and exit code 2, never a
silent default. ``--scenario`` (optional) selects a single named scenario in isolation (FR-016);
``--tag`` (optional, repeatable, exclusive with ``--scenario``) selects the scenarios carrying a
tag; omitted, the full committed golden set runs. ``--trace`` records each repetition turn by turn
in the run record (``transcript.py``), and ``python -m concierge.evals report`` renders records as
HTML (``report.py``).

Design for testability (INV-001: no network in any test): every entry point below accepts an
injectable ``model_factory`` (default :func:`concierge.brain.model.build_model`, i.e. production's
own model — this is what makes a real, credentialed run possible) and an injectable
``scenario_dir``. Tests always pass a deterministic scripted factory and never touch argv's default
model — see ``tests/unit/test_eval_run_command.py``.

Seam for #54 (Langfuse run tracking): :func:`run_scenarios` returns a plain :class:`RunResult` —
one :class:`ScenarioRunResult` per scenario, each carrying every repetition's pass/fail and its
:class:`~concierge.evals.assertions.AssertionResult` list. #54 hangs a run-record writer off the
`RunResult` this function returns (in :func:`main`, right after :func:`run_scenarios` completes and
before/alongside :func:`format_report`) without changing this module's return shape. The subjective
tier (also #54/#55) is a second, separately-reported assertion tier that must not affect
``ScenarioRunResult.passed`` here — nothing in this module currently reports subjective results,
which is the seam: it slots in as an additional field on ``RepetitionResult``/``ScenarioRunResult``
that :func:`format_report` shows separately, per FR-015/SC-007's "does not fail the run" rule.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import contextvars
import dataclasses
import os
import sys
import uuid
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, tzinfo
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, cast

from concierge.config import (
    LOCATION_ACCURACY_CONFIG_KEY,
    LOCATION_CONFIG_KEY,
    LOCATION_STATUS_CONFIG_KEY,
    TIMEZONE_CONFIG_KEY,
    ModelTier,
)
from concierge.evals.assertions import (
    AssertionResult,
    evaluate_all,
    evaluate_no_handle_spoken,
    is_subjective,
    observed_tool_calls,
)
from concierge.evals.environment import (
    EvalEnvironment,
    EvalEnvironmentError,
    RepetitionSession,
    StubSession,
    TeardownFailure,
    real_environment,
)
from concierge.evals.metrics import (
    MetricSamples,
    ModelMeter,
    RepetitionMetrics,
    format_summary,
    repetition_metrics,
    summarise,
)
from concierge.evals.records import RUN_RECORDS_DIR
from concierge.evals.runner import (
    ScenarioModelError,
    ScenarioScriptError,
    run_scenario,
    scripted_message,
    scripted_resume,
    scripted_say,
)
from concierge.evals.scenario import (
    ScenarioDefinition,
    SeedBooking,
    load_scenario_dir,
    load_scenario_file,
)
from concierge.evals.trace import RunTrace, TurnKind
from concierge.evals.transcript import (
    collect_handles,
    expected_tool_sequences,
    repetition_transcript,
)
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import DataConsentKind
from concierge.tools.handles import (
    IDENTIFIER_FIELDS,
    HandleStore,
    get_handle_store,
    looks_like_a_handle,
)
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

if TYPE_CHECKING:
    from concierge.brain.graph import ModelFactory
    from concierge.evals.assertions import Assertion

#: Where the committed golden set lives — the same directory `#52`'s scenarios ship in.
SCENARIOS_DIR = Path(__file__).resolve().parent / "scenarios"

#: The principal every eval run drives the graph as. A fixed, fake identity — the harness never
#: reaches a real backend (INV-001), so there is no real user to impersonate; a stable id just
#: keeps StubBackend's per-principal booking state reproducible across repetitions.
EVAL_PRINCIPAL = Principal(user_id="eval-harness")

#: The fixed clock every committed golden scenario (#52) is authored against — Friday
#: 2026-07-17T12:00Z, chosen (per test_eval_golden_set.py's own docstring) so busy `biz_salon_1`'s
#: first free day is Monday 2026-07-20 and quiet `biz_salon_2` opens the very next day. The scenario
#: JSON turns hardcode dates/times relative to this anchor (e.g. "this Monday at 3pm" ->
#: 2026-07-20T15:00), so a real run MUST construct `StubBackend` with this same `now` — the real
#: wall clock would make every hardcoded slot stale/past and silently change which reasoning path
#: the scenario actually exercises (verified: without this, `hold_create_booking` against a
#: real-clock StubBackend refuses a now-past 2026-07-20 slot, the gate loops back to the model
#: instead of pausing, and the whole scenario silently runs a different path than the one authored).
GOLDEN_SET_NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)

#: Where the simulated caller is, and what their clock says. A real caller's device usually reports
#: both, so a scenario run without them would exercise a search that never happens in production
#: (and a date resolved in UTC). Fortitude Valley, Brisbane, with a good fix; the zone is the one
#: the stub's salons keep. A scenario opts out with ``"shares_location": false`` to grade the
#: no-position path.
EVAL_LOCATION: tuple[float, float] = (-27.4577, 153.0356)
EVAL_LOCATION_ACCURACY_M = 50.0
EVAL_TIMEZONE = "Australia/Brisbane"


def _golden_backend(definition: ScenarioDefinition) -> StubBackend | None:
    """A golden case runs in its set's own world (``grading/fixture_v3.py`` for v3), with its own
    seed if it has one; every other scenario keeps the plain stub, so no existing assertion moves."""
    if definition.golden is None:
        return None
    from concierge.evals.grading.fixture_v3 import backend_for

    return backend_for(*definition.golden)


def _clock_for(definition: ScenarioDefinition) -> datetime:
    """The pinned clock a scenario runs at: its golden set's (or its case seed's), else
    :data:`GOLDEN_SET_NOW`."""
    if definition.golden is not None:
        from concierge.evals.grading.fixture_v3 import now_for

        return now_for(*definition.golden) or GOLDEN_SET_NOW
    return GOLDEN_SET_NOW


def _caller_for(definition: ScenarioDefinition) -> tuple[tuple[float, float], str]:
    """Where the simulated caller is and their device's zone: :data:`EVAL_LOCATION` in
    :data:`EVAL_TIMEZONE`, unless a golden case's seed puts them elsewhere (LT-04's caller in
    London)."""
    if definition.golden is not None:
        from concierge.evals.grading.fixture_v3 import caller_for

        moved = caller_for(*definition.golden)
        if moved is not None:
            return moved
    return EVAL_LOCATION, EVAL_TIMEZONE


def stub_environment() -> EvalEnvironment:
    """The default environment: a fresh in-memory backend per repetition, on the golden-set clock,
    with the scenario's seeded bookings planted. Nothing to undo."""

    async def begin(definition: ScenarioDefinition) -> RepetitionSession:
        backend = _golden_backend(definition) or StubBackend(now=GOLDEN_SET_NOW)
        apply_seed_bookings(backend, definition.seed_bookings)
        apply_calendar_fixtures(backend, definition)
        apply_data_consents(backend, definition)
        apply_seed_preferences(backend, definition)
        return StubSession(backend)

    return EvalEnvironment(
        name="stub",
        principal=EVAL_PRINCIPAL,
        scenario_dir=SCENARIOS_DIR,
        pin_clock=True,
        placeholders={},
        allow_seed_bookings=True,
        new_backend=lambda: StubBackend(now=GOLDEN_SET_NOW),
        begin=begin,
    )


def build_environment(
    backend: str = "stub",
    *,
    environ: Mapping[str, str] | None = None,
    transport: Any = None,
) -> EvalEnvironment:
    """The environment ``--backend`` names (FR-056): the stub unless ``real`` is asked for.

    ``real`` reads the test settings from ``environ`` (the process environment by default) and
    raises :class:`~concierge.evals.environment.EvalEnvironmentError` — building nothing — when a
    setting is missing or the host is not permitted (FR-059).
    """
    if backend == "stub":
        return stub_environment()
    if backend == "real":
        return real_environment(os.environ if environ is None else environ, transport=transport)
    raise EvalEnvironmentError(f"unknown backend {backend!r}: choose 'stub' or 'real'")


def apply_seed_bookings(backend: StubBackend, seeds: Iterable[SeedBooking]) -> None:
    """Plant a scenario's seeded bookings on a fresh backend (FR-060).

    The caller's own are owned by :data:`EVAL_PRINCIPAL` explicitly, so they show in its schedule;
    another owner's occupy the slot without ever appearing there.
    """
    for seed in seeds:
        backend.seed_booking(
            owner=seed.owner,
            business_id=seed.business_id,
            service=seed.service,
            start_at=seed.start_at,
            location_id=seed.location_id,
            staff_name=seed.staff_name,
            status=seed.status,
            appears=seed.appears,
            user_id=EVAL_PRINCIPAL.user_id if seed.owner == "caller" else None,
        )


def apply_calendar_fixtures(backend: StubBackend, definition: ScenarioDefinition) -> None:
    """Grant the calendar consent and plant the calendar items a scenario asks for (SC-003).

    The stub's calendar is the eval caller's own: its consent and items are not per-principal."""
    if definition.calendar_consent:
        backend.set_data_consent(DataConsentKind.CALENDAR, True)
    for item in definition.seed_calendar_items:
        backend.seed_calendar_item(
            title=item.title,
            start_at=item.start_at,
            end_at=item.end_at,
            kind=item.kind,
            calendar=item.calendar,
            weekly=item.weekly,
        )


def apply_data_consents(backend: StubBackend, definition: ScenarioDefinition) -> None:
    """Grant the previous-bookings consent a scenario asks for: the consent the caller memory card
    is gated on (concierge-agent-parity FR-001/FR-002). Not granted, the stub reads it as never
    given, as the backend does."""
    if definition.previous_bookings_consent:
        backend.set_data_consent(DataConsentKind.PREVIOUS_BOOKINGS, True)


def apply_seed_preferences(backend: StubBackend, definition: ScenarioDefinition) -> None:
    """Plant the preferences the eval caller stated in an earlier session (concierge-agent-parity
    Phase 1b), the "next session" a scenario then plays."""
    for seed in definition.seed_preferences:
        backend.seed_preference(EVAL_PRINCIPAL.user_id, seed.kind, seed.value)


def runnable(definitions: list[ScenarioDefinition]) -> list[ScenarioDefinition]:
    """The scenarios this run can grade: those whose ``requires`` capabilities are all on."""
    from concierge.evals.flags import stamp_flags

    on = {name for name, value in stamp_flags().items() if value}
    return [d for d in definitions if set(d.requires) <= on]


#: What :class:`_PinnedDatetime` answers: :data:`GOLDEN_SET_NOW`, or a golden set's own clock
#: for the duration of one of its runs (:func:`pinned_clock`).
_PINNED_NOW: contextvars.ContextVar[datetime] = contextvars.ContextVar(
    "pinned_now", default=GOLDEN_SET_NOW
)


class _PinnedDatetime(datetime):
    """``datetime`` shim whose ``now`` answers with :data:`GOLDEN_SET_NOW`.

    Always tz-aware (the real naive-``now()`` form is never used by the one call site this shim
    exists for — ``capabilities.current_date``'s ``datetime.now(UTC)``).
    """

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> Self:
        current = _PINNED_NOW.get()
        pinned = current.astimezone(tz) if tz is not None else current
        return cls.fromtimestamp(pinned.timestamp(), tz=pinned.tzinfo)


@contextlib.contextmanager
def pinned_clock(now: datetime | None = None) -> Any:
    """Pin the wall-clock reads on the tool path to :data:`GOLDEN_SET_NOW` (#57).

    ``StubBackend(now=GOLDEN_SET_NOW)`` pins the availability grid, but ``current_date`` resolves
    ``now=None`` from the real clock (``capabilities.py``) — the tool wrapper passes nothing. Left
    unpinned, a real model correctly asks for today's date, gets the wall clock, and searches the
    grid in a window it cannot cover: every ``get_availability`` returns ``[]`` and every scenario
    silently exercises an unauthored path. ``search_providers``' date check
    (``tools._search_window``) reads the clock too: unpinned, every golden-set date is "already
    passed" and every dated search is refused. Pinning here keeps INV-002 intact — production graph,
    tools, and gate run unmodified; the clock is environment, exactly like the backend fixture.
    """
    token = _PINNED_NOW.set(now or GOLDEN_SET_NOW)
    _install_pinned_datetime()
    try:
        yield
    finally:
        _remove_pinned_datetime()
        _PINNED_NOW.reset(token)


#: How many :func:`pinned_clock` blocks are open, and the ``datetime`` each patched module had
#: before the first: ``--concurrency`` runs repetitions side by side in one process, each in its
#: own block. The modules are patched once and restored when the last block closes; what ``now``
#: answers is each task's own (:data:`_PINNED_NOW` is a context variable, and every repetition
#: runs in its own task). Saved and restored per block instead, a block that closed while another
#: was open restored the real clock under it, and the last to close put the shim back for good.
_pinned_blocks = 0
_unpinned: list[tuple[Any, Any]] = []


def _install_pinned_datetime() -> None:
    global _pinned_blocks
    import concierge.tools as tools
    from concierge.tools import capabilities

    if _pinned_blocks == 0:
        _unpinned[:] = [(module, module.datetime) for module in (capabilities, tools)]
        for module, _ in _unpinned:
            module.datetime = _PinnedDatetime
    _pinned_blocks += 1


@contextlib.contextmanager
def _real_datetime() -> Any:
    """The real ``datetime`` in the patched modules for the length of a SYNCHRONOUS block,
    while other repetitions' clocks are pinned: building a graph. Its tools' argument schemas
    are built then, and resolve the name ``datetime`` in ``concierge.tools``: built under another
    repetition's pin, every ``start_at`` was refused as "not an instance of _PinnedDatetime".
    Nothing else runs during a block with no ``await``, so no other repetition sees the swap."""
    if not _unpinned:
        yield
        return
    for module, original in _unpinned:
        module.datetime = original
    try:
        yield
    finally:
        for module, _ in _unpinned:
            module.datetime = _PinnedDatetime


def _remove_pinned_datetime() -> None:
    global _pinned_blocks
    _pinned_blocks -= 1
    if _pinned_blocks == 0:
        for module, original in _unpinned:
            module.datetime = original
        _unpinned.clear()


@dataclass(frozen=True)
class UsageTotals:
    """Token usage aggregated over a set of model calls (one repetition, scenario, or whole run).

    ``model_calls`` is reported alongside the token counts because it is the multiplier that
    explains them: a turn is not one call — every tool call is another round trip that resends the
    entire fixed prefix (system prompt + tool schemas), so calls-per-conversation is what turns a
    ~4.6k-token prefix into ~50k input tokens for a four-turn scenario.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    model_calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: UsageTotals) -> UsageTotals:
        return UsageTotals(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            model_calls=self.model_calls + other.model_calls,
        )

    @staticmethod
    def from_trace(trace: RunTrace) -> UsageTotals:
        """Sum every model call across every turn of one conversation."""
        total = UsageTotals()
        for turn in trace.turns:
            for u in turn.usage:
                total = total + UsageTotals(
                    input_tokens=u.input_tokens,
                    output_tokens=u.output_tokens,
                    cached_input_tokens=u.cached_input_tokens,
                    model_calls=1,
                )
        return total


@dataclass(frozen=True)
class RepetitionResult:
    """The outcome of ONE repetition of ONE scenario.

    ``assertion_results`` holds only STRUCTURAL assertion outcomes — the ones that decide
    ``passed`` (FR-020's pass^k). ``subjective_assertion_results`` (FR-015) is a SEPARATE tier:
    tone/register/concision assertions (:func:`~concierge.evals.assertions.is_subjective`),
    reported alongside the structural ones but never folded into ``passed`` — a subjective-only
    failure leaves this repetition, its scenario, and the whole run passing (SC-007).
    """

    repetition_index: int  # 0-based
    passed: bool
    assertion_results: list[AssertionResult] = field(default_factory=list)
    subjective_assertion_results: list[AssertionResult] = field(default_factory=list)
    # Timing/pass/tool-call aggregates for this repetition (#71), summed across every
    # TurnTrace.duration_seconds/agent_passes/tool_call_count the run produced (#70). ``None`` only
    # when the repetition never reached the trace (e.g. ``ScenarioScriptError`` — see
    # ``_run_one_repetition``'s except branch); a completed repetition always sums to a real value,
    # zero included, never ``None`` (a no-tool-call repetition still records duration and passes).
    total_duration_seconds: float | None = None
    total_agent_passes: int | None = None
    total_tool_call_count: int | None = None
    # How many of this repetition's turns any agent pass of which ran on the deep tier
    # (fast-deep-lane-routing FR-013/SC-004). ``None`` exactly when the timing fields above are.
    escalated_turns: int | None = None
    # Token usage summed over every model call this repetition made (FR-021's "enough identity to
    # know what code state it reflects" extended to cost: a record that cannot say what a run spent
    # cannot answer whether the run was worth repeating). Zeroed when the provider reports no usage.
    usage: UsageTotals = field(default_factory=lambda: UsageTotals())
    # What this repetition's teardown could not undo (FR-058); always empty on the stub.
    teardown_failures: list[TeardownFailure] = field(default_factory=list)
    # concierge-agent-parity FR-014 (``metrics.py``): measured on every repetition that produced a
    # trace, a diverged script's completed turns included. ``None`` only for a hand-built result.
    metrics: RepetitionMetrics | None = None
    # ``--trace``: this repetition turn by turn (``transcript.py`` has the schema). ``None`` when
    # the run was not traced, which keeps the record exactly as it was without the flag.
    transcript: dict[str, Any] | None = None
    # ``--golden``: the code grader's result for this repetition (``grading/run_golden.py``).
    # ``None`` for every scenario that is not a golden case, which keeps their records unchanged.
    golden_grade: dict[str, Any] | None = None
    # A model call raised and ended this repetition (``runner.ScenarioModelError``, FX-01): the
    # error, and the turn it ended. Such a repetition is INVALID, to be re-run: not passed, and
    # never graded, because nothing the model decided was heard.
    error: str | None = None
    error_turn: int | None = None


@dataclass(frozen=True)
class ScenarioRunResult:
    """``pass^k`` for a single scenario: passes only when every repetition passed STRUCTURALLY
    (FR-020). Subjective-tier outcomes (FR-015) never affect ``passed`` — see ``subjective_failed``.

    ``passing_count`` / ``repetitions`` is exactly the "m/k" SC-010 requires the report to show.
    """

    scenario_name: str
    repetitions: int
    repetition_results: list[RepetitionResult]
    # The scenario's tags (``scenario.py``), carried to the record for the parity comparison.
    tags: tuple[str, ...] = ()
    # ``--trace``: each ``tool_sequence`` assertion's expected order, for the report's summary.
    # ``None`` when the run was not traced.
    expected_tool_sequences: list[list[str | list[str]]] | None = None

    @property
    def samples(self) -> MetricSamples | None:
        """Every repetition's FR-014 measurements pooled, or ``None`` when none was measured."""
        measured = [r.metrics for r in self.repetition_results if r.metrics is not None]
        return MetricSamples.from_repetitions(measured) if measured else None

    @property
    def passing_count(self) -> int:
        return sum(1 for r in self.repetition_results if r.passed)

    @property
    def passed(self) -> bool:
        """pass^k: EVERY repetition must have passed STRUCTURALLY — an intermittent scenario is
        FAILED. Subjective-tier results play no part in this verdict (FR-015/SC-007).
        """
        return self.repetitions > 0 and self.passing_count == self.repetitions

    @property
    def usage(self) -> UsageTotals:
        """Token usage summed over every repetition of this scenario."""
        total = UsageTotals()
        for r in self.repetition_results:
            total = total + r.usage
        return total

    @property
    def teardown_failures(self) -> list[TeardownFailure]:
        return [f for r in self.repetition_results for f in r.teardown_failures]

    @property
    def errors(self) -> list[dict[str, Any]]:
        """Each repetition a model error ended (FX-01): ``{"repetition", "turn", "error"}``."""
        return [
            {"repetition": r.repetition_index, "turn": r.error_turn, "error": r.error}
            for r in self.repetition_results
            if r.error is not None
        ]

    @property
    def subjective_failed(self) -> bool:
        """True when at least one repetition had a failing subjective-tier assertion — advisory
        only (SC-007): never consulted by ``passed`` or ``RunResult.passed``, purely for
        :func:`format_report` to surface separately.
        """
        return any(
            not a.passed for r in self.repetition_results for a in r.subjective_assertion_results
        )


@dataclass(frozen=True)
class RunResult:
    """The whole run: one :class:`ScenarioRunResult` per scenario that ran."""

    repetitions: int
    scenario_results: list[ScenarioRunResult]

    @property
    def passed(self) -> bool:
        return bool(self.scenario_results) and all(s.passed for s in self.scenario_results)

    @property
    def teardown_failures(self) -> list[TeardownFailure]:
        """Everything a real run could not undo, across the whole run (FR-058)."""
        return [f for s in self.scenario_results for f in s.teardown_failures]

    @property
    def usage(self) -> UsageTotals:
        """Token usage summed over every scenario in this run."""
        total = UsageTotals()
        for s in self.scenario_results:
            total = total + s.usage
        return total


class NoScenariosSelectedError(ValueError):
    """Raised when a named single-scenario selection matches nothing in the scenario directory."""


@dataclass(frozen=True)
class ModelErrorAssertion:
    """A synthetic pseudo-assertion for a repetition a model call ended (FX-01): the connector
    gave no answer after its retries, or the provider raised. Like
    :class:`ScriptDivergenceAssertion`, never declarable by a scenario file; unlike it, not a
    reasoning failure: the repetition is INVALID and is re-run, not scored."""

    detail: str


@dataclass(frozen=True)
class ScriptDivergenceAssertion:
    """A synthetic pseudo-assertion representing a scenario SCRIPT/graph mismatch (a scripted
    ``resume`` turn found no gate interrupt pending, or a scripted ``message`` turn found one
    already pending — :class:`~concierge.evals.runner.ScenarioScriptError`), rather than a
    structural assertion the scenario author wrote.

    This is deliberately reported as an ordinary failing assertion (FR-012's report format) instead
    of letting the exception crash the whole run: a model that never proposes the expected write —
    so the scenario's second scripted turn (a RESUME) finds nothing pending to resume — is exactly
    the kind of wrong-reasoning outcome this harness exists to catch, not a harness bug to blow up
    on. It never appears in a scenario file's own "assertions" list and is not part of
    :data:`~concierge.evals.assertions.Assertion`'s parsed vocabulary (FR-003 is unaffected: no
    scenario can declare this kind).
    """

    detail: str


def _cache_per_graph(model_factory: ModelFactory) -> ModelFactory:
    """Wrap ``model_factory`` so it builds its underlying model AT MOST ONCE per tier per graph
    invocation lifetime, even though ``graph.py``'s ``agent``/``_side_reply`` nodes call
    ``model_factory(tier, tools)`` fresh on every node execution (``graph.py:413,568`` — not once
    per graph).

    This matters for stateful scripted models (a queue of canned responses consumed turn by turn,
    e.g. every ``ScriptedModel`` in this codebase's eval tests): a caller-supplied factory that
    naively builds a NEW model instance on every call would hand back a freshly-reset response queue
    on the SECOND agent call within the very same conversation (e.g. after ``confirm`` resolves and
    the graph loops back to ``agent`` — see ``builder.add_edge("confirm", "agent")``), silently
    replaying the first scripted response forever instead of advancing. Production's own
    ``build_model`` is naturally idempotent here (it is stateless — a fresh client each call behaves
    identically), so this wrapper is a no-op in behaviour for the real run path and exists purely to
    make scripted, stateful test factories safe to write without every caller having to know this
    per-node-call detail itself.

    Per tier, not once: a turn that escalates must reach the deep tier's model (fast-deep-lane-
    routing FR-009), and one cached model would serve every pass on whichever tier was built first.
    A scripted factory that builds a fresh queue per call gets one queue per tier, so a script
    meant to run across an escalation closes over a single model instead.

    Per tier AND catalog, as ``brain/model.py::build_model`` keeps them: under ``model_decides`` the
    consent judge asks for the deep tier with its own one-tool catalog (#286). Keyed by tier alone,
    it was handed the agent's deep model, never saw ``consent_verdict``, and read every answer at a
    hold as unclear.
    """
    from concierge.brain.model import _catalog_key

    cached: dict[Any, Any] = {}

    def wrapped(tier: Any, tools: Any) -> Any:
        key = (tier, _catalog_key(list(tools or [])))
        if key not in cached:
            cached[key] = model_factory(tier, tools)
        return cached[key]

    return wrapped


def _scripted_turns(definition: ScenarioDefinition) -> list[Any]:
    build = {
        TurnKind.MESSAGE: scripted_message,
        TurnKind.RESUME: scripted_resume,
        TurnKind.SAY: scripted_say,
    }
    return [build[t.kind](t.content) for t in definition.turns]


async def _resolve_judged_assertions(assertions: list[Any], trace: Any) -> None:
    """Fill ``trace.judged`` for every judged assertion, in as few vendor calls as possible.

    Runs HERE rather than inside ``evaluate`` because evaluation is a pure function of
    ``(assertion, trace)`` with no I/O (INV-004) and must stay that way: a stored trace has to
    re-evaluate to the same verdict offline, long after the vendor is unreachable.

    One call per TURN, asking that turn's whole question set at once — the vendor answers a batch in
    a single round trip, so three questions about one reply cost what one does. Every failure mode
    (disabled, unconfigured, no SDK, timeout, vendor error) leaves ``judged`` empty for that turn,
    which the evaluator reports as "not asked" rather than as a verdict in either direction.
    """
    from concierge.config import get_settings
    from concierge.decisions import QUESTIONS, build_client
    from concierge.evals.assertions import JudgedReplyAssertion

    judged = [a for a in assertions if isinstance(a, JudgedReplyAssertion)]
    if not judged:
        return

    settings = get_settings()
    if not settings.typesafe_judge_enabled:
        return

    client = build_client(
        api_key=settings.typesafe_api_key, timeout_ms=settings.typesafe_timeout_ms
    )

    by_turn: dict[int, set[str]] = {}
    for assertion in judged:
        if assertion.question in QUESTIONS:
            by_turn.setdefault(assertion.turn, set()).add(assertion.question)

    for turn_index, keys in sorted(by_turn.items()):
        reply = next(
            (t.assistant_reply for t in trace.turns if t.turn_index == turn_index),
            None,
        )
        if not reply:
            continue
        verdicts = await client.decide(reply, {k: QUESTIONS[k] for k in sorted(keys)})
        if verdicts is None:
            continue
        for key, probability in verdicts.items():
            trace.judged[(turn_index, key)] = probability

    aclose = getattr(client, "aclose", None)
    if aclose is not None:
        await aclose()


async def _resolve_handles(trace: RunTrace, store: HandleStore, conversation_id: str) -> None:
    """Fill ``trace.resolved_handles`` with the identifier behind every identifier-field handle a
    tool call carried, read through ``conversation_id``'s own map in ``store``.

    Since the vendor boundary (FR-017) the model only ever sees handles, so a scenario asserting
    ``"business_id": "biz_salon_1"`` is asking which business the model PICKED — a question the
    handle answers only through this map. Resolved here, at the async boundary, for the same reason
    as ``_resolve_judged_assertions``: evaluation stays a pure function of the trace (INV-004).
    A handle this conversation never issued (unknown, or minted in another one) is left out, and
    so matches nothing.
    """
    for turn in trace.turns:
        for call in turn.tool_calls:
            for name in IDENTIFIER_FIELDS:
                value = call.args.get(name)
                if not isinstance(value, str) or not looks_like_a_handle(value):
                    continue
                if value in trace.resolved_handles:
                    continue
                resolved = await store.resolve(conversation_id, value)
                if resolved is not None:
                    trace.resolved_handles[value] = resolved


async def _readable_handles(
    trace: RunTrace, store: HandleStore, conversation_id: str
) -> dict[str, str]:
    """Every handle in ``trace``'s tool arguments and results, mapped to the identifier it stands
    for in this conversation — for ``--trace``, which shows the stub identifier, not the handle."""
    handles = dict(trace.resolved_handles)
    for handle in sorted(collect_handles(trace) - set(handles)):
        resolved = await store.resolve(conversation_id, handle)
        if resolved is not None:
            handles[handle] = resolved
    return handles


#: ``--judge``: the golden-set judge for this run and its latest calibration — set by
#: :func:`main` around the run, read by :func:`_golden_grade`. A context variable, not a parameter
#: threaded through every repetition layer, because only golden runs read it and ``None`` (no
#: judge) leaves every other path exactly as it was.
GOLDEN_JUDGE: contextvars.ContextVar[tuple[Any, dict[str, Any]] | None] = contextvars.ContextVar(
    "golden_judge", default=None
)


async def _golden_grade(
    definition: ScenarioDefinition,
    trace: RunTrace,
    backend: Any,
    before: dict[str, Any] | None,
    caller_id: str,
    repetition_index: int,
    keep_run: bool,
) -> dict[str, Any] | None:
    """``--golden``: the code grade of this repetition (and the judge's, with ``--judge``), or
    ``None`` for an ordinary scenario. A diverged script is graded on the turns it completed,
    like any other evidence."""
    if definition.golden is None or before is None:
        return None
    from concierge.evals.grading.run_golden import grade_repetition, snapshot

    after = snapshot(backend, caller_id)
    if after is None:
        return None
    grade = grade_repetition(
        golden_ref=definition.golden,
        trace=trace,
        before=before,
        after=after,
        caller_id=caller_id,
        run_id=f"rep-{repetition_index}",
        history_consent=definition.previous_bookings_consent,
        keep_run=True,
    )
    judging = GOLDEN_JUDGE.get()
    if judging is not None:
        from concierge.evals.grading.judge import judge_run, merge

        judge, calibration = judging
        golden_set, case_id = definition.golden
        merge(grade, await judge_run(judge, golden_set, case_id, grade["run"]), calibration)
    if not keep_run:
        grade.pop("run")
    return grade


async def _run_one_repetition(
    definition: ScenarioDefinition,
    repetition_index: int,
    *,
    model_factory: ModelFactory,
    run_id: str | None = None,
    environment: EvalEnvironment | None = None,
    record_trace: bool = False,
) -> RepetitionResult:
    """Run one repetition on ``environment``'s backend, then undo whatever it created (FR-057).

    The teardown runs in a ``finally`` — a repetition that diverged, or raised, has still booked
    what it booked — and cannot raise out of here: what it could not undo is returned on the
    result (FR-058).
    """
    environment = environment or stub_environment()
    session = await environment.begin(definition)
    try:
        result = await _drive_repetition(
            definition,
            repetition_index,
            backend=session.backend,
            environment=environment,
            model_factory=model_factory,
            run_id=run_id,
            record_trace=record_trace,
        )
    finally:
        failures = await session.teardown()
    return dataclasses.replace(result, teardown_failures=failures)


async def _drive_repetition(
    definition: ScenarioDefinition,
    repetition_index: int,
    *,
    backend: Any,
    environment: EvalEnvironment,
    model_factory: ModelFactory,
    run_id: str | None = None,
    record_trace: bool = False,
) -> RepetitionResult:
    """Drive one fresh graph (fresh backend, fresh checkpointer, fresh thread) through one scenario.

    A fresh :class:`StubBackend`/checkpointer per repetition is deliberate: repetitions must be
    independent trials of the SAME scripted conversation, never accumulating booking state from a
    prior repetition (which would make later repetitions diverge from the scenario's own fixture
    assumptions, e.g. the deterministic hold/booking-ref sequence #52's scenarios rely on).

    ``run_id`` (#54), when given, becomes the Langfuse ``session_id`` for this repetition's graph
    invocation via the SAME ``callbacks()``/``trace_metadata()`` seam ``api/__init__.py`` uses —
    every repetition of every scenario in one eval run shares that one session_id, which is what
    groups an eval run's traces into one readable object in Langfuse (FR-021's tracking
    requirement). Both helpers are no-ops when Langfuse keys are unset (``configure_tracing()``
    never having been called, or called with nothing configured), so an untraced run reaches this
    code path unchanged — it is simply never given a non-empty callback list or metadata dict.

    ``record_trace`` (``--trace``) attaches the repetition's turn-by-turn transcript to the result.
    """
    from langchain_core.runnables import RunnableConfig
    from langgraph.checkpoint.memory import InMemorySaver

    from concierge.brain.graph import build_graph
    from concierge.observability import callbacks, trace_metadata

    principal = environment.principal
    # Counted at the model (FR-014): every call, including the ones no message records.
    meter = ModelMeter()
    with _real_datetime():
        graph = build_graph(
            backend,
            checkpointer=InMemorySaver(),
            model_factory=_cache_per_graph(meter.wrap(model_factory)),
        )
    thread_id = f"{definition.name}:rep-{repetition_index}"
    position, device_zone = _caller_for(definition)
    config: RunnableConfig = {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: principal,
            "thread_id": thread_id,
            LOCATION_CONFIG_KEY: position if definition.shares_location else None,
            LOCATION_ACCURACY_CONFIG_KEY: (
                EVAL_LOCATION_ACCURACY_M if definition.shares_location else None
            ),
            LOCATION_STATUS_CONFIG_KEY: definition.location_status,
            TIMEZONE_CONFIG_KEY: device_zone,
        },
        "callbacks": callbacks(),
        "metadata": (
            trace_metadata(
                user_id=principal.user_id,
                session_id=run_id,
                modality="eval",
            )
            if run_id is not None
            else {}
        ),
    }
    golden_before = None
    if definition.golden is not None:
        from concierge.evals.grading.run_golden import snapshot

        golden_before = snapshot(backend, principal.user_id)
    try:
        with (
            pinned_clock(_clock_for(definition))
            if environment.pin_clock
            else contextlib.nullcontext()
        ):
            trace = await run_scenario(
                graph,
                config,
                _scripted_turns(definition),
                scenario_name=definition.name,
                stop_after_commit=definition.stop_after_commit,
                meter=meter,
            )
    except ScenarioScriptError as exc:
        # The model's behaviour diverged from what the scenario script expects strongly enough that
        # the runner itself cannot proceed (e.g. it never proposed the write the scenario's next
        # scripted turn expects to resume) — a real reasoning failure, reported like any other
        # failed assertion (FR-012) rather than crashing the whole eval run.
        #
        # `ScriptDivergenceAssertion` is deliberately NOT a member of `assertions.Assertion`'s
        # closed union (that union is the scenario-file-declarable vocabulary, FR-003's boundary —
        # this is a harness-internal synthetic assertion no scenario file can ever name). The cast
        # only widens the static type of `AssertionResult.assertion` for this one construction;
        # every consumer of `AssertionResult` (format_report here, and any future reader) only ever
        # reads `type(assertion).__name__`/reason/etc, which `ScriptDivergenceAssertion` satisfies
        # structurally like any other assertion dataclass.
        #
        # The partial trace the runner attached (#75) is the only evidence of WHY the script
        # diverged: the turn before the one that could not run is where the model chose to ask a
        # question / report a failure instead of proposing the write. Surface its tool calls and
        # reply exactly as an ordinary assertion failure would, so the report is actionable
        # without re-running the scenario. Timing/pass/tool-call aggregates stay ``None`` on this
        # path on purpose — a partial conversation's sums would skew #71's per-pass comparisons.
        swallowed = _swallowed_model_error(exc.trace)
        if swallowed is not None:
            return await _errored_repetition(
                swallowed,
                definition,
                repetition_index,
                thread_id=thread_id,
                record_trace=record_trace,
            )
        prior_turn = exc.trace.turns[-1] if exc.trace.turns else None
        reason = str(exc)
        if prior_turn is not None:
            reason += f" (turn {prior_turn.turn_index} reply was: {prior_turn.assistant_reply!r})"
        synthetic = AssertionResult(
            assertion=cast("Assertion", ScriptDivergenceAssertion(detail=str(exc))),
            passed=False,
            reason=reason,
            diverging_turn=exc.turn_index,
            observed_tool_calls=observed_tool_calls(exc.trace),
        )
        # The turns it did complete still reached the caller: measured all the same (FR-014).
        await _resolve_handles(exc.trace, get_handle_store(), thread_id)
        transcript = (
            repetition_transcript(
                exc.trace,
                [synthetic],
                repetition_index=repetition_index,
                passed=False,
                handles=await _readable_handles(exc.trace, get_handle_store(), thread_id),
                diverged_at_turn=exc.turn_index,
            )
            if record_trace
            else None
        )
        return RepetitionResult(
            repetition_index=repetition_index,
            passed=False,
            assertion_results=[synthetic],
            metrics=repetition_metrics(definition, exc.trace),
            transcript=transcript,
            golden_grade=await _golden_grade(
                definition,
                exc.trace,
                backend,
                golden_before,
                principal.user_id,
                repetition_index,
                record_trace,
            ),
        )
    except ScenarioModelError as exc:
        return await _errored_repetition(
            exc, definition, repetition_index, thread_id=thread_id, record_trace=record_trace
        )
    swallowed = _swallowed_model_error(trace)
    if swallowed is not None:
        return await _errored_repetition(
            swallowed, definition, repetition_index, thread_id=thread_id, record_trace=record_trace
        )
    await _resolve_judged_assertions(definition.assertions, trace)
    # The graph's tools and its confirm node issue handles from the process-wide store; this
    # conversation's map in it is what the model's handles mean.
    await _resolve_handles(trace, get_handle_store(), thread_id)
    # #158: a global check on EVERY scenario, stub and real, that no assistant reply read an opaque
    # handle out to the caller. No scenario file declares it, so none can leave it out.
    all_results = [*evaluate_all(definition.assertions, trace), evaluate_no_handle_spoken(trace)]
    # FR-015: subjective-tier assertions (tone/register/concision) are evaluated like any other
    # assertion but reported in a SEPARATE tier — they must never affect `passed` (SC-007).
    structural_results = [r for r in all_results if not is_subjective(r.assertion)]
    subjective_results = [r for r in all_results if is_subjective(r.assertion)]
    passed = all(r.passed for r in structural_results)
    golden_grade = await _golden_grade(
        definition, trace, backend, golden_before, principal.user_id, repetition_index, record_trace
    )
    if golden_grade is not None:
        from concierge.evals.grading.run_golden import all_passed

        passed = passed and all_passed(golden_grade)
    transcript = (
        repetition_transcript(
            trace,
            all_results,
            repetition_index=repetition_index,
            passed=passed,
            handles=await _readable_handles(trace, get_handle_store(), thread_id),
        )
        if record_trace
        else None
    )
    # #71: sum #70's per-turn timing/pass/tool-call fields across this repetition's turns, here —
    # the only place the RunTrace this repetition produced is still in scope before it is discarded
    # (references.md's "instrumentation hazards": RunTrace is otherwise dropped on the floor).
    return RepetitionResult(
        repetition_index=repetition_index,
        passed=passed,
        assertion_results=structural_results,
        subjective_assertion_results=subjective_results,
        total_duration_seconds=sum(t.duration_seconds for t in trace.turns),
        total_agent_passes=sum(t.agent_passes for t in trace.turns),
        total_tool_call_count=sum(t.tool_call_count for t in trace.turns),
        escalated_turns=sum(1 for t in trace.turns if ModelTier.DEEP.value in t.tiers),
        usage=UsageTotals.from_trace(trace),
        metrics=repetition_metrics(definition, trace),
        transcript=transcript,
        golden_grade=golden_grade,
    )


def _swallowed_model_error(trace: RunTrace) -> ScenarioModelError | None:
    """The first model call that raised in a run the graph carried on with: a node answered
    around it (a side reply's static fallback, a rewrite left undone), so what followed was not
    what the model said (FX-01). ``None`` when every call answered."""
    for turn in trace.turns:
        for note in turn.connector_notes:
            if "error" in note:
                return ScenarioModelError(
                    f"a model call raised and the graph answered around it: {note['error']}",
                    trace=trace,
                    turn_index=turn.turn_index,
                )
    return None


async def _errored_repetition(
    exc: ScenarioModelError,
    definition: ScenarioDefinition,
    repetition_index: int,
    *,
    thread_id: str,
    record_trace: bool,
) -> RepetitionResult:
    """A repetition a model call ended (FX-01): INVALID, reported with the error and the turns
    it completed, never graded. Measured like any other, so its cost is not hidden."""
    error = str(exc.__cause__ or exc)
    synthetic = AssertionResult(
        assertion=cast("Assertion", ModelErrorAssertion(detail=error)),
        passed=False,
        reason=f"INVALID, re-run: a model call raised at turn {exc.turn_index}: {error}",
        diverging_turn=exc.turn_index,
        observed_tool_calls=observed_tool_calls(exc.trace),
    )
    await _resolve_handles(exc.trace, get_handle_store(), thread_id)
    transcript = (
        repetition_transcript(
            exc.trace,
            [synthetic],
            repetition_index=repetition_index,
            passed=False,
            handles=await _readable_handles(exc.trace, get_handle_store(), thread_id),
            diverged_at_turn=exc.turn_index,
            error=error,
        )
        if record_trace
        else None
    )
    return RepetitionResult(
        repetition_index=repetition_index,
        passed=False,
        assertion_results=[synthetic],
        usage=UsageTotals.from_trace(exc.trace),
        metrics=repetition_metrics(definition, exc.trace),
        transcript=transcript,
        error=error,
        error_turn=exc.turn_index,
    )


async def run_scenario_k_times(
    definition: ScenarioDefinition,
    repetitions: int,
    *,
    model_factory: ModelFactory,
    run_id: str | None = None,
    environment: EvalEnvironment | None = None,
    record_trace: bool = False,
) -> ScenarioRunResult:
    """Run one scenario exactly ``repetitions`` times (TC-025), each an independent trial.

    ``run_id`` (#54) is passed straight through to every repetition's graph invocation as the
    Langfuse ``session_id`` (see :func:`_run_one_repetition`) — every repetition of every scenario
    in the same eval run shares this one id, which is what groups them in Langfuse.
    """
    reps = [
        await _run_one_repetition(
            definition,
            i,
            model_factory=model_factory,
            run_id=run_id,
            environment=environment,
            record_trace=record_trace,
        )
        for i in range(repetitions)
    ]
    return _scenario_result(definition, reps, record_trace=record_trace)


def _scenario_result(
    definition: ScenarioDefinition, reps: list[RepetitionResult], *, record_trace: bool
) -> ScenarioRunResult:
    return ScenarioRunResult(
        scenario_name=definition.name,
        repetitions=len(reps),
        repetition_results=reps,
        tags=definition.tags,
        expected_tool_sequences=(
            expected_tool_sequences(definition.assertions) if record_trace else None
        ),
    )


async def _run_concurrently(
    definitions: list[ScenarioDefinition],
    repetitions: int,
    concurrency: int,
    *,
    model_factory: ModelFactory,
    run_id: str | None,
    environment: EvalEnvironment,
    record_trace: bool,
) -> list[ScenarioRunResult]:
    """Every repetition of every scenario, at most ``concurrency`` at once, collected in the
    order a sequential run makes them (``--concurrency``).

    Each repetition is already its own world: a fresh backend from ``environment.begin``, a
    fresh graph and checkpointer, its own thread id (``<scenario>:rep-<i>``, which also keys its
    handle map in the process-wide handle store), its own model meter, and its own task, so the
    pinned clock (:func:`pinned_clock`) and the judge context variable are its own. What a
    repetition shares with the others is read-only for it (the settings, the bound models) or
    only a cache key: a preference saved in one bumps the eval caller's change counter
    (``tools.preferences.changed``), which makes another repetition re-read its own card from
    its own backend; the card is the same. A failure in one cancels the rest, as it ends a
    sequential run."""
    gate = asyncio.Semaphore(concurrency)

    async def one(definition: ScenarioDefinition, index: int) -> RepetitionResult:
        async with gate:
            return await _run_one_repetition(
                definition,
                index,
                model_factory=model_factory,
                run_id=run_id,
                environment=environment,
                record_trace=record_trace,
            )

    async with asyncio.TaskGroup() as group:
        tasks = [[group.create_task(one(d, i)) for i in range(repetitions)] for d in definitions]
    return [
        _scenario_result(d, [t.result() for t in reps], record_trace=record_trace)
        for d, reps in zip(definitions, tasks, strict=True)
    ]


async def run_scenarios(
    *,
    repetitions: int,
    scenario_name: str | None = None,
    scenario_dir: Path | None = None,
    model_factory: ModelFactory | None = None,
    run_id: str | None = None,
    environment: EvalEnvironment | None = None,
    tags: Sequence[str] | None = None,
    record_trace: bool = False,
    concurrency: int = 1,
    only: Collection[str] | None = None,
) -> RunResult:
    """Run the golden set (or one named scenario) ``repetitions`` times each.

    ``repetitions`` is a required keyword argument with no default at this layer either — the
    refusal-on-missing-count guarantee (FR-019) lives at the CLI boundary (:func:`main`), but this
    function does not supply a fallback value of its own, so a caller cannot silently default it by
    skipping the flag either.

    ``model_factory`` defaults to production's own :func:`concierge.brain.model.build_model` when
    omitted — this is what makes ``python -m concierge.evals`` runnable against the graph's already-
    configured real model with no further wiring. Tests always pass a scripted factory instead
    (INV-001).

    ``run_id`` (#54) is this run's identity for Langfuse grouping (see
    :func:`run_scenario_k_times`) — ``main()`` generates one and also uses it as the local run
    record's ``run_id`` (``concierge.evals.records``), so a traced run's Langfuse session and its
    local record share one id. ``RunResult``'s own shape is unchanged (the seam ``run.py``'s module
    docstring documents): the id is a pass-through parameter here, not a new field on the result.

    ``tags`` (``--tag``), when given, keeps only the scenarios carrying at least one of them; none
    left is :class:`NoScenariosSelectedError`. ``record_trace`` (``--trace``) records every
    repetition turn by turn (``transcript.py``).

    ``only`` (``--split``), when given, keeps only the scenarios it names, after ``tags``; none
    left is :class:`NoScenariosSelectedError`.

    ``concurrency`` (``--concurrency``) runs up to that many repetitions at once, scenarios and
    repetitions alike, and collects them in the order a sequential run would
    (:func:`_run_concurrently`). 1, the default, runs them one after another as always.
    """
    if repetitions < 1:
        raise ValueError(f"repetitions must be >= 1, got {repetitions}")
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")

    environment = environment or stub_environment()
    scenario_dir = scenario_dir if scenario_dir is not None else environment.scenario_dir
    # Only a real environment has placeholders to fill, so a stub file is parsed exactly as before.
    placeholders = environment.placeholders or None

    if model_factory is None:
        from concierge.brain.model import build_model

        model_factory = build_model

    if scenario_name is not None:
        path = scenario_dir / f"{scenario_name}.json"
        if not path.is_file():
            raise NoScenariosSelectedError(f"no scenario named {scenario_name!r} in {scenario_dir}")
        definitions = [
            load_scenario_file(
                path,
                placeholders=placeholders,
                allow_seed_bookings=environment.allow_seed_bookings,
            )
        ]
    else:
        definitions = load_scenario_dir(
            scenario_dir,
            placeholders=placeholders,
            allow_seed_bookings=environment.allow_seed_bookings,
        )
        if not definitions:
            raise NoScenariosSelectedError(f"no scenario files found in {scenario_dir}")

    if tags:
        wanted = set(tags)
        definitions = [d for d in definitions if wanted & set(d.tags)]
        if not definitions:
            raise NoScenariosSelectedError(
                f"no scenario tagged {', '.join(sorted(wanted))} in {scenario_dir}"
            )

    if only is not None:
        definitions = [d for d in definitions if d.name in only]
        if not definitions:
            raise NoScenariosSelectedError("no selected scenario is in the requested split")

    able = runnable(definitions)
    if not able:
        missing = sorted({r for d in definitions for r in d.requires})
        raise NoScenariosSelectedError(
            f"no scenario can run without --with {','.join(missing)}"
            if missing
            else "no scenarios selected"
        )
    kept = {d.name for d in able}
    skipped = sorted(d.name for d in definitions if d.name not in kept)
    if skipped:
        print(
            f"skipped {len(skipped)} scenario(s) needing a capability this run left off: "
            + ", ".join(skipped),
            file=sys.stderr,
        )
    definitions = able
    if concurrency > 1:
        if not environment.pin_clock or environment.name != "stub":
            # A real backend is one shared test account: two conversations at once would book
            # into each other's schedule, and its teardown assumes one at a time.
            raise ValueError("--concurrency above 1 runs on the stub backend only")
        scenario_results = await _run_concurrently(
            definitions,
            repetitions,
            concurrency,
            model_factory=model_factory,
            run_id=run_id,
            environment=environment,
            record_trace=record_trace,
        )
        return RunResult(repetitions=repetitions, scenario_results=scenario_results)
    scenario_results = [
        await run_scenario_k_times(
            d,
            repetitions,
            model_factory=model_factory,
            run_id=run_id,
            environment=environment,
            record_trace=record_trace,
        )
        for d in definitions
    ]
    return RunResult(repetitions=repetitions, scenario_results=scenario_results)


def _usage_suffix(usage: UsageTotals, repetitions: int) -> str:
    """The per-scenario cost tail, e.g. ``" — 12.4k tok, 11 calls/conv"``.

    Reported per CONVERSATION rather than per run: the per-run figure scales with ``k`` and so says
    more about how many times a scenario was repeated than about what the scenario costs. Empty
    when the provider reported no usage, so a report against a fake model is unchanged.
    """
    if not usage.model_calls or repetitions < 1:
        return ""
    per_conv_tokens = usage.total_tokens / repetitions
    per_conv_calls = usage.model_calls / repetitions
    return f" — {per_conv_tokens / 1000:.1f}k tok, {per_conv_calls:.1f} calls/conv"


def format_report(result: RunResult, *, flags: Mapping[str, bool] | None = None) -> str:
    """Render a :class:`RunResult` as a human-readable report.

    Per-scenario line always shows the pass^k count (m/k) so an intermittent scenario's partial
    success is visible even when it is reported FAILED (SC-010). Every failing repetition's
    failures are then detailed: scenario name, diverging turn, failed assertion, and observed tool
    calls (FR-012/TC-012) — all four are already on :class:`AssertionResult`, formatted here rather
    than re-derived.
    """
    lines: list[str] = []
    lines.append(f"Eval run: {result.repetitions} repetition(s) per scenario")
    if flags is not None:
        lines.append(
            "Capabilities: " + ", ".join(f"{n}={'on' if v else 'off'}" for n, v in flags.items())
        )
    lines.append("")

    for scenario in result.scenario_results:
        verdict = "PASSED" if scenario.passed else "FAILED"
        lines.append(
            f"[{verdict}] {scenario.scenario_name} "
            f"({scenario.passing_count}/{scenario.repetitions} repetitions passed)"
            + _usage_suffix(scenario.usage, scenario.repetitions)
        )
        samples = scenario.samples
        if samples is not None:
            lines.append("    metrics: " + format_summary(summarise(samples, [scenario.passed])))
        if not scenario.passed:
            for rep in scenario.repetition_results:
                if rep.passed:
                    continue
                for assertion_result in rep.assertion_results:
                    if assertion_result.passed:
                        continue
                    lines.append(
                        f"    repetition {rep.repetition_index}: "
                        f"assertion {type(assertion_result.assertion).__name__} failed "
                        f"at turn {assertion_result.diverging_turn!r}: {assertion_result.reason}"
                    )
                    lines.append(
                        f"        observed tool calls: {assertion_result.observed_tool_calls}"
                    )

        # FR-015/SC-007: subjective-tier failures are shown for EVERY scenario, pass or fail —
        # advisory, never gating, but never hidden either.
        if scenario.subjective_failed:
            lines.append(f"    [SUBJECTIVE] {scenario.scenario_name} has advisory failures:")
            for rep in scenario.repetition_results:
                for assertion_result in rep.subjective_assertion_results:
                    if assertion_result.passed:
                        continue
                    lines.append(
                        f"        repetition {rep.repetition_index}: "
                        f"assertion {type(assertion_result.assertion).__name__} failed "
                        f"at turn {assertion_result.diverging_turn!r}: {assertion_result.reason}"
                    )
    grades = [
        r.golden_grade
        for s in result.scenario_results
        for r in s.repetition_results
        if r.golden_grade is not None
    ]
    if grades:
        from concierge.evals.grading.run_golden import format_grades

        lines.extend(format_grades(grades))
    errored = [(s.scenario_name, e) for s in result.scenario_results for e in s.errors]
    if errored:
        lines.append("")
        lines.append(
            f"INVALID: {len(errored)} repetition(s) ended by a model error, not graded "
            "(re-run them; FX-01):"
        )
        for name, e in errored:
            lines.append(f"    {name} repetition {e['repetition']} turn {e['turn']}: {e['error']}")
    failures = result.teardown_failures
    if failures:
        lines.append("")
        lines.append(
            f"TEARDOWN FAILED for {len(failures)} item(s) — these may still exist on the backend:"
        )
        for failure in failures:
            lines.append(f"    {failure['kind']} {failure['ref']}: {failure['reason']}")
    lines.append("")
    total = result.usage
    if total.model_calls:
        lines.append(
            f"USAGE: {total.model_calls} model call(s), "
            f"{total.input_tokens:,} in / {total.output_tokens:,} out "
            f"({total.cached_input_tokens:,} cached)"
        )
    measured = [(s.samples, s.passed) for s in result.scenario_results if s.samples is not None]
    if measured:
        pooled = MetricSamples.pool(m for m, _ in measured)
        lines.append("METRICS: " + format_summary(summarise(pooled, [p for _, p in measured])))
        passed = sum(1 for _, p in measured if p)
        lines.append(f"PASS^{result.repetitions}: {passed}/{len(measured)} scenario(s)")
    lines.append("RESULT: " + ("PASSED" if result.passed else "FAILED"))
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m concierge.evals",
        description=(
            "Run the concierge eval golden set (or one named scenario) against the graph's "
            "configured model, k times per scenario (pass^k)."
        ),
        epilog="Use triage --help or label --help to work with saved run records.",
    )
    # No `default=` — an omitted flag is a missing required argument, refused by argparse itself
    # with a usage error and exit code 2 (FR-019/SC-011: no implicit default, ever).
    parser.add_argument(
        "--repetitions",
        "-k",
        type=int,
        required=True,
        help="Number of times to run EACH scenario. Required — there is no default (FR-019).",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--scenario",
        type=str,
        default=None,
        help="Run only the named scenario (by its 'name' field) instead of the full golden set.",
    )
    selection.add_argument(
        "--tag",
        dest="tags",
        action="append",
        default=None,
        metavar="TAG",
        help=(
            "Run only the scenarios carrying this tag (e.g. booking, cancel, reschedule, waitlist, "
            "calendar, search, pricing, preferences). Repeat to run several groups."
        ),
    )
    parser.add_argument(
        "--golden",
        type=str,
        default=None,
        metavar="SET",
        help=(
            "Run the owner's golden set (e.g. v3): the cases that run on today's stub, graded by "
            "the code grader against each case's answer key. Combine with --tag, --rubric or "
            "--scenario <CASE-ID>."
        ),
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help=(
            "With --golden: also grade each run with the LLM judge (CONCIERGE_JUDGE_*). Its FAILs "
            "count; the latest 'judge calibrate' agreement is reported with the run."
        ),
    )
    parser.add_argument(
        "--allow-same-judge",
        action="store_true",
        help=(
            "With --judge: let the judge be the model under test. Refused without it (G-D39): "
            "a model grading its own replies is not an independent judge."
        ),
    )
    parser.add_argument(
        "--rubric",
        dest="rubrics",
        action="append",
        default=None,
        metavar="RUBRIC",
        help="With --golden: only the cases of this rubric (e.g. 'Booking'). Repeatable.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        metavar="NAME",
        help=(
            "With --golden: only the cases of this split (tune, select or test) of the set's "
            "committed splits.json. Combines with --tag, --rubric or --scenario."
        ),
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help=(
            "Record every repetition turn by turn in the run record (tool calls and arguments, "
            "result gists, gate events, replies, cost). Stub backend only. Render it with "
            "'python -m concierge.evals report'."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=("stub", "real"),
        default="stub",
        help=(
            "Where the conversations happen. 'stub' (default): the in-memory backend. 'real': the "
            "squoot_be named by CONCIERGE_TEST_BACKEND_BASE_URL, on a permitted test host only; "
            "everything the run books is undone afterwards (FR-056..FR-059)."
        ),
    )
    parser.add_argument(
        "--with",
        dest="with_capabilities",
        type=str,
        default="",
        metavar="CAPABILITIES",
        help=(
            "Comma-separated capabilities to switch ON for this run: memory, verifier, skills, "
            "tools, preferences, spoken. Every one not named is switched OFF, so a run without "
            "--with is the baseline; a scenario that requires one not named is skipped. "
            "The record stamps the set (concierge-agent-parity FR-015)."
        ),
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Run up to N repetitions at once (cases and repetitions alike), each in its own "
            "stub world, thread and clock. Results, report and record keep the order of a "
            "sequential run. Default 1: one after another. Stub backend only. On claude_cli, "
            "CONCIERGE_CLAUDE_CLI_CONCURRENCY (default 4) still bounds the CLIs running at once."
        ),
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    model_factory: ModelFactory | None = None,
    scenario_dir: Path | None = None,
    record_dir: Path = RUN_RECORDS_DIR,
    environ: Mapping[str, str] | None = None,
    transport: Any = None,
    judge: Any = None,
) -> int:
    """The CLI entrypoint. Returns a process exit code (0 = every scenario passed pass^k; 1 =
    at least one scenario failed; argparse itself exits 2 directly on a missing/malformed flag,
    e.g. an omitted ``--repetitions``, before this function's body runs at all).

    ``model_factory`` is accepted here (defaulting to ``None``, i.e. production's ``build_model``
    once :func:`run_scenarios` resolves it) purely so tests can drive this exact function — the
    documented single command's own entrypoint — with a scripted model and no argv/subprocess
    boundary in the way (TC-013).

    #54's run-tracking seam: right after :func:`run_scenarios` completes, a run record is built and
    written (``concierge.evals.records``) — this happens unconditionally, whether or not Langfuse
    keys are set (FR-021's "every run MUST be recorded", untraced-but-tracked). Langfuse grouping
    (``configure_tracing``/``callbacks``/``trace_metadata``) is attempted first so the graph
    invocations inside ``run_scenarios`` carry the run's ``session_id`` when keys ARE set; when they
    are not, ``configure_tracing()`` returns ``False`` and every downstream call in this module is
    already a documented no-op (``observability/__init__.py``), so this call costs nothing and
    reaches no network (INV-001) — the run record is written regardless (``traced=False``).
    """
    import asyncio

    from concierge.evals.flags import CapabilityError, capabilities_applied, parse_with
    from concierge.evals.records import build_run_record, write_run_record
    from concierge.observability import configure_tracing, flush

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["compare"]:
        from concierge.evals.parity import compare_main

        return compare_main(argv[1:])
    if argv[:1] == ["diff"]:
        from concierge.evals.case_diff import diff_main

        return diff_main(argv[1:])
    if argv[:1] == ["split"]:
        from concierge.evals.splits import split_main

        return split_main(argv[1:])
    if argv[:1] == ["report"]:
        from concierge.evals.report import report_main

        return report_main(argv[1:])
    if argv[:1] == ["triage"]:
        from concierge.evals.triage import triage_main

        return triage_main(argv[1:])
    if argv[:1] == ["label"]:
        from concierge.evals.labels import label_main

        return label_main(argv[1:])
    if argv[:1] == ["spoken"]:
        from concierge.evals.spoken import spoken_main

        return spoken_main(argv[1:])
    if argv[:1] == ["golden"]:
        from concierge.evals.grading.golden import golden_main

        return golden_main(argv[1:], judge=judge)
    if argv[:1] == ["judge"]:
        from concierge.evals.grading.judge import judge_main

        return judge_main(argv[1:], judge=judge)
    if argv[:1] == ["langfuse"]:
        from concierge.evals.langfuse_pull import langfuse_main

        return langfuse_main(argv[1:], environ=environ, transport=transport)

    args = _build_arg_parser().parse_args(argv)
    if args.trace and args.backend != "stub":
        # A trace holds tool results and replies verbatim: only stub fixture data may land in one.
        print(
            "error: --trace records stub data only; it cannot be used with --backend real",
            file=sys.stderr,
        )
        return 2
    tags = args.tags
    if args.concurrency < 1:
        print("error: --concurrency must be 1 or more", file=sys.stderr)
        return 2
    if args.concurrency > 1 and args.backend != "stub":
        print("error: --concurrency above 1 runs on the stub backend only", file=sys.stderr)
        return 2
    if args.rubrics and not args.golden:
        print("error: --rubric needs --golden", file=sys.stderr)
        return 2
    if args.split and not args.golden:
        print("error: --split needs --golden", file=sys.stderr)
        return 2
    only: set[str] | None = None
    if args.golden:
        from concierge.evals.grading.golden import golden_dir
        from concierge.evals.grading.runnability import rubric_tag

        if args.backend != "stub":
            print("error: --golden runs on the stub backend only", file=sys.stderr)
            return 2
        try:
            scenario_dir = golden_dir(args.golden) / "scenarios"
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if not scenario_dir.is_dir():
            print(f"error: no golden set {args.golden!r} with runnable scenarios", file=sys.stderr)
            return 2
        if args.rubrics:
            if args.tags:
                print("error: use --rubric or --tag with --golden, not both", file=sys.stderr)
                return 2
            tags = [rubric_tag(r) for r in args.rubrics]
        if args.split:
            from concierge.evals.splits import load_split

            try:
                only = load_split(args.golden, args.split)
            except ValueError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
    judging: tuple[Any, dict[str, Any]] | None = None
    if args.judge:
        if not args.golden:
            print("error: --judge needs --golden", file=sys.stderr)
            return 2
        from concierge.evals.grading.judge import calibration_status, judge_from_settings

        try:
            chosen = judge if judge is not None else judge_from_settings()
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        judging = (chosen, calibration_status(args.golden, chosen))
        if chosen.same_as_under_test:
            if not args.allow_same_judge:
                # A model grading its own replies agrees with itself (golden R5: Sonnet judged
                # Sonnet and failed Q06 20 times to Opus's 12 on like transcripts; FX-02, G-D39).
                print(
                    f"error: the judge ({chosen.model_id}) is the model under test "
                    f"({', '.join(sorted(set(chosen.under_test.values())))}); set another "
                    "CONCIERGE_JUDGE_MODEL, re-judge the record later with 'judge rejudge', or "
                    "pass --allow-same-judge",
                    file=sys.stderr,
                )
                return 2
            print(
                f"warning: the judge ({chosen.model_id}) is the model under test "
                "(--allow-same-judge); the run record says so",
                file=sys.stderr,
            )
    try:
        capabilities = parse_with(args.with_capabilities)
    except CapabilityError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # Before tracing, before anything else is built: a real run that cannot be trusted with the
    # target it was given must not start (FR-059).
    try:
        environment = build_environment(args.backend, environ=environ, transport=transport)
    except EvalEnvironmentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    run_id = uuid.uuid4().hex[:12]
    traced = configure_tracing()

    try:
        # The capabilities hold for the whole run and for the record (its model ids are read
        # here too), then the shell's settings come back (FR-015).
        with capabilities_applied(capabilities) as flags:
            judge_token = GOLDEN_JUDGE.set(judging)
            try:
                result = asyncio.run(
                    run_scenarios(
                        repetitions=args.repetitions,
                        scenario_name=args.scenario,
                        scenario_dir=scenario_dir,
                        model_factory=model_factory,
                        run_id=run_id,
                        environment=environment,
                        tags=tags,
                        record_trace=args.trace,
                        concurrency=args.concurrency,
                        only=only,
                    )
                )
            finally:
                GOLDEN_JUDGE.reset(judge_token)
                flush()
            record = build_run_record(
                result,
                run_id=run_id,
                traced=traced,
                tags=["eval-harness"]
                + ([f"golden_{args.golden}"] if args.golden else [])
                + ([f"split_{args.split}"] if args.split else []),
                backend=environment.name,
                flags=flags,
            )
    # ScenarioDefinitionError and CapabilityError are ValueErrors.
    except (NoScenariosSelectedError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    record_path = write_run_record(record, directory=record_dir)

    print(format_report(result, flags=flags))
    print(f"\nrun record: {record_path}")
    # A run that left something behind has not succeeded, whatever its scenarios said.
    return 0 if result.passed and not result.teardown_failures else 1
