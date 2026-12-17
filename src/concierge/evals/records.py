"""Persistent local run records (#54) — FR-021/TC-028, FR-022/TC-029.

Every completed eval run is written to a durable local JSON file identifying at minimum: what was
run (which scenarios), enough identity to know what code state it reflects (timestamp, run id, git
commit when cheaply available), the repetition count ``k``, and the per-scenario outcome
(passed/failed with m/k). Two runs are then comparable straight off their records — no re-run of
either (FR-022) — via :func:`compare`.

Format: one JSON file per run, under :data:`RUN_RECORDS_DIR`, named by the run's timestamp + id so a
directory listing sorts chronologically. JSON (not a database) because a run record is a small,
append-only, read-mostly artifact a developer may want to `git diff`-style eyeball or hand off in a
PR description (SC-012) — a single flat file per run is the simplest thing that is still diffable.
This directory is local-only (see ``.gitignore``): run records are a developer's local evidence
trail, not committed data, matching A8 ("recorded runs are compared by a person reading them").

This module has NO dependency on the graph, the model, or Langfuse — it only knows how to turn a
:class:`~concierge.evals.run.RunResult` into a small serialisable summary and back. Nothing here
performs network I/O (INV-001); the optional Langfuse *grouping* of the underlying traces is wired
separately in ``run.py::main`` via ``concierge.observability``, which is itself a no-op without keys.
"""

from __future__ import annotations

import json
import subprocess
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from concierge.evals.metrics import MetricSamples, MetricSummary, summarise

if TYPE_CHECKING:
    from concierge.evals.run import RunResult

#: Where run records are written by default. Local developer evidence, not committed data — added
#: to .gitignore. A sibling of the scenarios directory so both eval-harness artifacts live together.
RUN_RECORDS_DIR = Path(__file__).resolve().parent / "run-records"


@dataclass(frozen=True)
class RecordedUsage:
    """Token usage as persisted in a record — what a run actually spent.

    Recorded because a record holding only pass/fail cannot answer the question a paid-for k=10
    sweep immediately raises: was this worth repeating? ``model_calls`` is kept alongside the token
    counts because it is the multiplier that explains them — every tool call is another round trip
    resending the whole fixed prefix (system prompt + tool schemas).

    ``cached_input_tokens`` says whether ADR-0010's cached prefix did anything: it is 0 whenever
    caching is off or the endpoint ignores cache points, which is exactly when input cost is at its
    worst. Absent from records written before this field existed — readers default it to zero
    rather than treating an older record as unreadable.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    model_calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class ScenarioOutcome:
    """One scenario's recorded outcome — the per-scenario summary FR-021 requires, independent of
    the full ``AssertionResult`` detail (a record is a summary, not a re-runnable trace dump).
    """

    scenario_name: str
    passed: bool
    passing_count: int  # the "m" in "m/k"
    repetitions: int  # the "k" in "m/k" — equal to RunRecord.repetitions in practice, kept here
    # too so a scenario-level reader never has to reach back into the parent record.
    subjective_failed: bool = False
    # Timing/pass/tool-call aggregates (#71/FR-004), summed across every repetition's turns (see
    # ``run.py::RepetitionResult``). ``None`` — never ``0.0``/``0`` — is the ABSENT marker: either a
    # record written before this feature (FR-005/TC-007), or a repetition that never reached the
    # trace (a ``ScenarioScriptError``). A repetition that ran normally always contributes a real
    # number here, zero included, so an all-zero scenario still reads as measured, not absent.
    total_duration_seconds: float | None = None
    total_agent_passes: int | None = None
    total_tool_call_count: int | None = None
    # Turns, summed across every repetition, that any agent pass of which ran on the deep tier
    # (fast-deep-lane-routing FR-013): 0 for a scenario served on fast alone. Same ABSENT rule as
    # the totals above — ``None`` in a record written before routing.
    escalated_turns: int | None = None
    usage: RecordedUsage = field(default_factory=RecordedUsage)
    # The scenario's tags (``scenario.py``): which parity criteria read it (``parity.py``).
    tags: list[str] = field(default_factory=list)
    # concierge-agent-parity FR-014: every repetition's measurements, and their summary
    # (``metrics.py`` defines each). ``None`` in a record written before them.
    samples: MetricSamples | None = None
    summary: MetricSummary | None = None
    # ``--trace`` only: ``{"expected_tool_sequences": [...], "repetitions": [<transcript>, ...]}``,
    # each repetition turn by turn (``transcript.py`` has the schema). ``None`` otherwise, and then
    # the key is left out of the file entirely, so an untraced record is byte-for-byte what it was
    # before tracing existed (``write_run_record``).
    traces: dict[str, Any] | None = None
    # ``--golden`` only: the code grader's result per repetition (``grading/run_golden.py``).
    # ``None`` otherwise, and then the key is left out of the file, as ``traces`` is.
    golden: list[dict[str, Any]] | None = None
    # Each repetition a model error ended (FX-01): ``{"repetition", "turn", "error"}``. INVALID,
    # to re-run, never graded. ``None`` when there was none, and then the key is left out.
    errors: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class RunRecord:
    """One completed eval run, as persisted to disk.

    ``run_id`` is a short opaque identifier — also used as the Langfuse ``session_id`` when tracing
    is on (``run.py::main``), so a traced run's Langfuse session and its local record share one id
    and a developer can jump from one to the other.
    """

    run_id: str
    started_at: str  # ISO-8601 UTC, e.g. "2026-08-24T10:00:00+00:00"
    repetitions: int
    scenario_names: list[str]
    scenario_outcomes: list[ScenarioOutcome]
    passed: bool
    git_commit: str | None = None  # best-effort — None when unavailable (e.g. no git, shallow env)
    traced: bool = False  # whether Langfuse grouping was engaged for this run (keys were set)
    tags: list[str] = field(default_factory=list)
    # Resolved model identifier per tier (#71/FR-003), e.g. {"fast": "...", "deep": "..."} — keyed
    # by ModelTier.value (a plain str, not the enum itself, so this round-trips through JSON with no
    # custom decoding). Lets two records made against different models be told apart on disk even
    # though both tiers currently resolve to the SAME id in dev — that collision is expected and
    # correctly recorded, not a bug. ``None`` is the absent marker for a pre-feature record
    # (FR-005), distinct from an empty ``{}`` (a run that resolved zero tiers, which does not
    # currently happen but is not conflated with "field never existed").
    model_ids: dict[str, str] | None = None
    usage: RecordedUsage = field(default_factory=RecordedUsage)
    # The provider that served each tier (``Settings.provider_for``: "default" for the
    # ``bedrock_endpoint`` surface, else "deepseek", "claude_cli", ...), so a model id names a
    # model on a known surface. ``None``, and left out of the file, when not resolved.
    model_providers: dict[str, str] | None = None
    # A record written by ``judge rejudge`` (FX-02): the run it re-judged and the judge that did,
    # ``{"from_run_id", "from_record", "judge_model", "judge_provider", "prompt_sha",
    # "same_as_under_test", "git_commit", "rejudged_at"}``. ``None``, and left out, otherwise.
    rejudged: dict[str, Any] | None = None
    # Which backend the run's conversations happened on: "stub" or "real" (FR-056). A record from
    # before this field existed was a stub run.
    backend: str = "stub"
    # Every teardown that failed on a real run (FR-058): ``{"kind": "booking"|"waitlist", "ref",
    # "reason"}``. Whatever is listed here may still exist on the backend and needs cleaning up by
    # hand. Always empty for a stub run.
    teardown_failures: list[dict[str, str]] = field(default_factory=list)
    # Which Phase 1 capabilities were on for the run, as the settings read them back
    # (``flags.py``, concierge-agent-parity FR-015). ``None`` in a record written before them.
    flags: dict[str, bool] | None = None
    # FR-014 over every scenario of the run, pooled. ``None`` in a record written before them.
    summary: MetricSummary | None = None


def _current_git_commit() -> str | None:
    """The current commit hash, when cheaply available — never raises, never blocks a run record
    on git being installed/available/clean. Best-effort identity only (FR-021's "enough identity to
    know what code state it reflects"), not a requirement.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    commit = result.stdout.strip()
    return commit or None


def _sum_or_none(values: list[float | int | None]) -> float | int | None:
    """Sum ``values``, unless any is ``None`` — then the sum is ``None`` too.

    Used to roll a scenario's per-repetition timing/pass/tool-call totals up to one
    :class:`ScenarioOutcome`-level number. A repetition's aggregate is only ``None`` when it never
    reached the trace (a ``ScenarioScriptError`` — see ``run.py::_run_one_repetition``); silently
    summing the OTHER repetitions in that case would report a real-looking number for a scenario
    that only partially measured, which is worse than reporting the whole scenario as absent.
    """
    if any(v is None for v in values):
        return None
    return sum(v for v in values if v is not None)


#: Sentinel distinguishing "resolve model_ids from live settings" (the default) from an explicit
#: ``None`` (no model ids recorded at all). A dedicated object, not the string ``"__auto__"`` (as
#: ``git_commit`` uses) — ``model_ids``' actual type is ``dict[str, str] | None``, which a string
#: default can't share cleanly with mypy (`Non-overlapping equality check`), whereas `git_commit`'s
#: own type (`str | None`) can.
_AUTO_MODEL_IDS = object()


def _recorded_usage(totals: Any) -> RecordedUsage:
    """Convert a run-layer ``UsageTotals`` into its persisted form.

    Takes ``Any`` deliberately: ``records`` must keep its stated independence from the run layer
    (this module has no import-time dependency on the graph, the model, or ``run``), so the shape
    is read structurally rather than by importing the type.
    """
    return RecordedUsage(
        input_tokens=int(getattr(totals, "input_tokens", 0) or 0),
        output_tokens=int(getattr(totals, "output_tokens", 0) or 0),
        cached_input_tokens=int(getattr(totals, "cached_input_tokens", 0) or 0),
        model_calls=int(getattr(totals, "model_calls", 0) or 0),
    )


def _scenario_summary(scenario: Any) -> MetricSummary | None:
    """FR-014's summary of one scenario's samples, or ``None`` when the run layer measured none.
    Read structurally, as ``_recorded_usage`` reads usage."""
    samples = getattr(scenario, "samples", None)
    return None if samples is None else summarise(samples, [scenario.passed])


def _scenario_traces(scenario: Any) -> dict[str, Any] | None:
    """The ``--trace`` transcripts of one scenario's repetitions, or ``None`` when none was traced.
    Read structurally, as ``_recorded_usage`` reads usage."""
    transcripts = [
        r.transcript
        for r in scenario.repetition_results
        if getattr(r, "transcript", None) is not None
    ]
    if not transcripts:
        return None
    return {
        "expected_tool_sequences": list(getattr(scenario, "expected_tool_sequences", None) or []),
        "repetitions": transcripts,
    }


def _scenario_golden(scenario: Any) -> list[dict[str, Any]] | None:
    """The golden grades of one scenario's repetitions, or ``None`` for an ordinary scenario."""
    grades = [
        r.golden_grade
        for r in scenario.repetition_results
        if getattr(r, "golden_grade", None) is not None
    ]
    return grades or None


def configured_models() -> tuple[dict[str, str], dict[str, str]]:
    """``(model id per tier, provider per tier)`` as the brain resolves them now: the id
    ``build_model`` asks for (``brain.model.model_id_for``), which for a named provider
    (DeepSeek, ``claude_cli``) is that provider's own id. ``Settings.model_id`` alone named only
    the endpoint's, so every DeepSeek and ``claude_cli`` record said "" (golden R4, R5)."""
    from concierge.brain.model import model_id_for
    from concierge.config import ModelTier, get_settings

    settings = get_settings()
    return (
        {tier.value: model_id_for(tier) for tier in ModelTier},
        {tier.value: settings.provider_for(tier) for tier in ModelTier},
    )


def build_run_record(
    result: RunResult,
    *,
    run_id: str | None = None,
    started_at: datetime | None = None,
    traced: bool = False,
    tags: list[str] | None = None,
    git_commit: str | None = "__auto__",
    model_ids: dict[str, str] | None | object = _AUTO_MODEL_IDS,
    backend: str = "stub",
    flags: dict[str, bool] | None = None,
) -> RunRecord:
    """Build a :class:`RunRecord` from a completed :class:`~concierge.evals.run.RunResult`.

    ``git_commit="__auto__"`` (the default) resolves the commit via :func:`_current_git_commit`;
    pass an explicit value (including ``None``) to bypass that subprocess call — tests do this to
    stay hermetic and to assert the "unavailable" path deterministically.

    ``model_ids`` (the default, unset) resolves the CURRENTLY CONFIGURED model id per tier via
    ``Settings.model_id`` (FR-003) — the settings singleton, read at record-build time, not
    per-repetition (the harness runs one process against one configuration per invocation). Pass an
    explicit value (including ``None``) to bypass settings entirely — tests do this to stay
    hermetic and independent of whatever env the test process happens to carry.

    ``flags`` is the capability set the run had on (``flags.capabilities_applied``), stamped as
    given. The FR-014 metrics are read off each scenario's ``samples`` when the run layer measured
    them; a result without any (a hand-built one) records none.
    """
    resolved_run_id = run_id if run_id is not None else uuid.uuid4().hex[:12]
    resolved_started_at = (started_at or datetime.now(UTC)).isoformat()
    resolved_commit = _current_git_commit() if git_commit == "__auto__" else git_commit
    resolved_model_ids: dict[str, str] | None
    providers: dict[str, str] | None = None
    if model_ids is _AUTO_MODEL_IDS:
        resolved_model_ids, providers = configured_models()
    else:
        resolved_model_ids = cast("dict[str, str] | None", model_ids)

    outcomes = [
        ScenarioOutcome(
            scenario_name=s.scenario_name,
            passed=s.passed,
            passing_count=s.passing_count,
            repetitions=s.repetitions,
            subjective_failed=s.subjective_failed,
            total_duration_seconds=cast(
                "float | None",
                _sum_or_none([r.total_duration_seconds for r in s.repetition_results]),
            ),
            total_agent_passes=cast(
                "int | None", _sum_or_none([r.total_agent_passes for r in s.repetition_results])
            ),
            total_tool_call_count=cast(
                "int | None",
                _sum_or_none([r.total_tool_call_count for r in s.repetition_results]),
            ),
            escalated_turns=cast(
                "int | None", _sum_or_none([r.escalated_turns for r in s.repetition_results])
            ),
            usage=_recorded_usage(s.usage),
            tags=list(getattr(s, "tags", ())),
            samples=getattr(s, "samples", None),
            summary=_scenario_summary(s),
            traces=_scenario_traces(s),
            golden=_scenario_golden(s),
            errors=list(getattr(s, "errors", [])) or None,
        )
        for s in result.scenario_results
    ]
    measured = [o for o in outcomes if o.samples is not None]
    run_summary = (
        summarise(
            MetricSamples.pool(o.samples for o in measured if o.samples is not None),
            [o.passed for o in measured],
        )
        if measured
        else None
    )
    return RunRecord(
        run_id=resolved_run_id,
        started_at=resolved_started_at,
        repetitions=result.repetitions,
        scenario_names=[s.scenario_name for s in result.scenario_results],
        scenario_outcomes=outcomes,
        passed=result.passed,
        git_commit=resolved_commit,
        traced=traced,
        model_ids=resolved_model_ids,
        model_providers=providers,
        tags=list(tags or []),
        # getattr, not attribute access: `records` reads the run layer structurally (see
        # `_recorded_usage`), and a result built without usage reads as zeroed, never as a crash.
        usage=_recorded_usage(getattr(result, "usage", None)),
        backend=backend,
        teardown_failures=[dict(f) for f in getattr(result, "teardown_failures", [])],
        flags=dict(flags) if flags is not None else None,
        summary=run_summary,
    )


def _record_filename(record: RunRecord) -> str:
    # Timestamp first so a directory listing sorts chronologically; run_id keeps it unique even
    # when two runs start within the same second.
    safe_started_at = record.started_at.replace(":", "").replace("+00:00", "Z")
    return f"{safe_started_at}-{record.run_id}.json"


def write_run_record(record: RunRecord, *, directory: Path = RUN_RECORDS_DIR) -> Path:
    """Persist ``record`` as one JSON file under ``directory``. Returns the path written.

    Readable and diffable by design (indent=2, sorted keys) — a developer can ``git diff`` two
    records by hand even though the directory itself is gitignored.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / _record_filename(record)
    data = asdict(record)
    for key in ("model_providers", "rejudged"):
        if data.get(key) is None:
            data.pop(key, None)
    for outcome in data["scenario_outcomes"]:
        # An untraced outcome keeps the shape it had before ``--trace`` existed.
        if outcome.get("traces") is None:
            outcome.pop("traces", None)
        if outcome.get("golden") is None:
            outcome.pop("golden", None)
        if outcome.get("errors") is None:
            outcome.pop("errors", None)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _read_scenario_outcome(raw: dict[str, Any]) -> ScenarioOutcome:
    """Build one :class:`ScenarioOutcome` from its raw JSON dict, field-by-field with ``.get``
    defaults (FR-005) — NOT a ``ScenarioOutcome(**raw)`` splat. A splat raises ``TypeError`` the
    moment a required field is added to the dataclass and an OLD record (written before that field
    existed) is read back; ``.get`` with an explicit default is the only form that keeps a
    pre-feature record loadable, mirroring how the enclosing :func:`read_run_record` already reads
    ``RunRecord`` itself.
    """
    return ScenarioOutcome(
        scenario_name=raw["scenario_name"],
        passed=raw["passed"],
        passing_count=raw["passing_count"],
        repetitions=raw["repetitions"],
        subjective_failed=raw.get("subjective_failed", False),
        # Absent in a pre-#71 record -> .get returns None -> reads as ABSENT, never 0.0/0 (FR-005,
        # TC-007). A record written BY #71 always carries these keys with either a real number or an
        # explicit `null` (a ScenarioScriptError repetition), so `.get`'s default only ever fires on
        # a genuinely old record.
        total_duration_seconds=raw.get("total_duration_seconds"),
        total_agent_passes=raw.get("total_agent_passes"),
        total_tool_call_count=raw.get("total_tool_call_count"),
        # Absent in a record written before routing -> None, never 0 (FR-005).
        escalated_turns=raw.get("escalated_turns"),
        # Absent in a pre-#60 record -> zeroed usage, the same way the writer zeroes a run whose
        # provider reported no usage metadata.
        usage=RecordedUsage(**raw.get("usage", {})),
        tags=list(raw.get("tags", [])),
        # Absent in a record written before FR-014 -> None, never an empty measurement.
        samples=MetricSamples.from_dict(raw["samples"]) if raw.get("samples") else None,
        summary=MetricSummary.from_dict(raw["summary"]) if raw.get("summary") else None,
        # Present only on a ``--trace`` run.
        traces=raw.get("traces"),
        golden=raw.get("golden"),
        errors=raw.get("errors"),
    )


def read_run_record(path: Path) -> RunRecord:
    """Read one run record back from disk (FR-022's read side)."""
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    outcomes = [_read_scenario_outcome(o) for o in raw["scenario_outcomes"]]
    return RunRecord(
        run_id=raw["run_id"],
        started_at=raw["started_at"],
        repetitions=raw["repetitions"],
        scenario_names=list(raw["scenario_names"]),
        scenario_outcomes=outcomes,
        passed=raw["passed"],
        git_commit=raw.get("git_commit"),
        traced=raw.get("traced", False),
        tags=list(raw.get("tags", [])),
        # Absent in a pre-#71 record -> None, the same ABSENT marker as the timing fields (FR-005).
        model_ids=raw.get("model_ids"),
        model_providers=raw.get("model_providers"),
        rejudged=raw.get("rejudged"),
        usage=RecordedUsage(**raw.get("usage", {})),
        backend=raw.get("backend", "stub"),
        teardown_failures=[dict(f) for f in raw.get("teardown_failures", [])],
        flags=raw.get("flags"),
        summary=MetricSummary.from_dict(raw["summary"]) if raw.get("summary") else None,
    )


def list_run_records(directory: Path = RUN_RECORDS_DIR) -> list[Path]:
    """Every recorded run's path under ``directory``, oldest first (filename-sorted, see
    :func:`_record_filename`). Empty list when the directory does not exist yet — a fresh checkout
    has recorded no runs, which is a normal state, not an error.
    """
    if not directory.is_dir():
        return []
    return sorted(directory.glob("*.json"))


#: Minimum absolute tolerance, in seconds, below which a timing difference is never reported as
#: changed — the floor half of A5's "10% or 100ms, whichever is larger". Exists so that a scenario
#: with a tiny (near-zero) baseline duration doesn't get flagged on noise: 10% of 50ms is 5ms, which
#: is well inside ordinary scheduler/GC jitter.
TIMING_TOLERANCE_FLOOR_SECONDS = 0.1

#: Relative tolerance fraction, the other half of A5 — 10% of the "before" duration.
TIMING_TOLERANCE_FRACTION = 0.10


@dataclass(frozen=True)
class TimingComparison:
    """One scenario's ``total_duration_seconds`` compared across two runs (FR-006/A5).

    A separate frozen dataclass, not bare properties on :class:`ScenarioDelta`, because "changed on
    timing" needs to carry both the yes/no verdict AND the direction/magnitude together — rendering
    (:func:`format_comparison`) needs all three, and recomputing them separately risks the two
    falling out of sync.
    """

    before_seconds: float | None  # None when `before` is absent or its timing wasn't measured
    after_seconds: float | None  # None when `after` is absent or its timing wasn't measured

    @property
    def available(self) -> bool:
        """Whether both sides have a measured duration to compare at all (TC-010). ``False`` — never
        an exception, never a 0.0 stand-in — when either side is missing (an absent scenario, or a
        pre-timing-feature record on that side)."""
        return self.before_seconds is not None and self.after_seconds is not None

    @property
    def delta_seconds(self) -> float | None:
        """``after - before``: negative means faster, positive means slower. ``None`` when
        :attr:`available` is ``False``."""
        if self.before_seconds is None or self.after_seconds is None:
            return None
        return self.after_seconds - self.before_seconds

    @property
    def changed(self) -> bool:
        """Whether the timing difference exceeds tolerance (A5: 10% of `before`, or 100ms, whichever
        is larger). ``False`` whenever :attr:`available` is ``False`` — an unmeasurable comparison is
        reported as unavailable, never as "changed" (TC-010), and never as "unchanged" either; callers
        must check :attr:`available` before trusting this.

        Deliberately NOT a bare ``!=`` (see ``ScenarioDelta.score_changed`` for the anti-pattern this
        avoids) — a bare float ``!=`` here would flag every comparison as changed, exactly the noise
        the tolerance exists to suppress (TC-009).
        """
        delta = self.delta_seconds
        if delta is None or self.before_seconds is None:
            return False
        tolerance = max(
            TIMING_TOLERANCE_FRACTION * abs(self.before_seconds), TIMING_TOLERANCE_FLOOR_SECONDS
        )
        return abs(delta) > tolerance

    @property
    def direction(self) -> str | None:
        """``"faster"``/``"slower"`` for a `changed` comparison, ``None`` otherwise (unavailable, or
        within tolerance)."""
        if not self.changed or self.delta_seconds is None:
            return None
        return "faster" if self.delta_seconds < 0 else "slower"


@dataclass(frozen=True)
class ScenarioDelta:
    """One scenario's outcome across two runs — the unit :func:`compare` reports (FR-022)."""

    scenario_name: str
    before: ScenarioOutcome | None  # None when the scenario didn't exist/run in `record_a`
    after: ScenarioOutcome | None  # None when the scenario didn't exist/run in `record_b`

    @property
    def verdict_changed(self) -> bool:
        before_passed = self.before.passed if self.before else None
        after_passed = self.after.passed if self.after else None
        return before_passed != after_passed

    @property
    def score_changed(self) -> bool:
        before_score = (self.before.passing_count, self.before.repetitions) if self.before else None
        after_score = (self.after.passing_count, self.after.repetitions) if self.after else None
        return before_score != after_score

    @property
    def timing(self) -> TimingComparison:
        """This scenario's timing compared across the two runs (FR-006). Always constructible —
        never raises — even when one or both sides are absent or unmeasured; see
        :class:`TimingComparison`."""
        return TimingComparison(
            before_seconds=self.before.total_duration_seconds if self.before else None,
            after_seconds=self.after.total_duration_seconds if self.after else None,
        )

    @property
    def changed(self) -> bool:
        # Timing NEVER contributes here by design (FR-006/issue #72): a scenario's pass/fail verdict
        # must not flip on timing alone. Timing is reported alongside `changed`, via `.timing`, not
        # folded into it.
        return self.verdict_changed or self.score_changed


@dataclass(frozen=True)
class RunComparison:
    """The result of comparing two :class:`RunRecord`\\ s (FR-022/SC-009) — read straight off two
    already-written records, with no re-run of either.
    """

    run_a: RunRecord
    run_b: RunRecord
    deltas: list[ScenarioDelta]

    @property
    def changed_scenarios(self) -> list[ScenarioDelta]:
        """Only the scenarios whose verdict or m/k score differs between the two runs — the
        "what changed" view SC-009 asks for. Deliberately excludes timing-only differences (FR-006):
        timing never flips this list, use :attr:`timing_changed_scenarios` for that.
        """
        return [d for d in self.deltas if d.changed]

    @property
    def timing_changed_scenarios(self) -> list[ScenarioDelta]:
        """Scenarios whose measured duration moved beyond tolerance (FR-006/A5), reported
        independently of :attr:`changed_scenarios` — a scenario can pass in both runs with identical
        m/k and still show up here on timing alone, and a verdict/score change never implies a
        timing change or vice versa.
        """
        return [d for d in self.deltas if d.timing.changed]


def compare(record_a: RunRecord, record_b: RunRecord) -> RunComparison:
    """Compare two recorded runs scenario-by-scenario (FR-022, TC-029) — pure, no I/O, no re-run.

    ``record_a`` is conventionally the earlier/"before" run and ``record_b`` the later/"after" one
    (e.g. across a prompt change), but nothing here depends on that ordering; the caller decides
    what "before"/"after" means for their comparison.
    """
    by_name_a = {o.scenario_name: o for o in record_a.scenario_outcomes}
    by_name_b = {o.scenario_name: o for o in record_b.scenario_outcomes}
    all_names = sorted(set(by_name_a) | set(by_name_b))
    deltas = [
        ScenarioDelta(scenario_name=name, before=by_name_a.get(name), after=by_name_b.get(name))
        for name in all_names
    ]
    return RunComparison(run_a=record_a, run_b=record_b, deltas=deltas)


def _format_timing_line(delta: ScenarioDelta) -> str:
    """Render one scenario's timing change as "name: 2.40s -> 1.90s (0.50s faster)" (FR-006's own
    example format). Only called for a delta whose ``timing.changed`` is ``True``, so
    ``before_seconds``/``after_seconds``/``delta_seconds`` are always real numbers here — see
    :meth:`TimingComparison.changed`.
    """
    timing = delta.timing
    assert timing.before_seconds is not None
    assert timing.after_seconds is not None
    assert timing.delta_seconds is not None
    return (
        f"{delta.scenario_name}: {timing.before_seconds:.2f}s -> {timing.after_seconds:.2f}s "
        f"({abs(timing.delta_seconds):.2f}s {timing.direction})"
    )


def format_comparison(comparison: RunComparison) -> str:
    """Render a :class:`RunComparison` as a human-readable diff report."""
    lines: list[str] = []
    lines.append(f"Comparing run {comparison.run_a.run_id} -> {comparison.run_b.run_id}")
    lines.append(f"  before: {comparison.run_a.started_at} (commit={comparison.run_a.git_commit})")
    lines.append(f"  after:  {comparison.run_b.started_at} (commit={comparison.run_b.git_commit})")
    lines.append("")

    changed = comparison.changed_scenarios
    if not changed:
        lines.append("No scenario changed verdict or passing count.")
    else:
        for delta in changed:
            before_desc = (
                f"{'PASSED' if delta.before.passed else 'FAILED'} "
                f"({delta.before.passing_count}/{delta.before.repetitions})"
                if delta.before
                else "absent"
            )
            after_desc = (
                f"{'PASSED' if delta.after.passed else 'FAILED'} "
                f"({delta.after.passing_count}/{delta.after.repetitions})"
                if delta.after
                else "absent"
            )
            lines.append(f"[CHANGED] {delta.scenario_name}: {before_desc} -> {after_desc}")

    # Timing is reported as its own section, independent of verdict/score (FR-006): a scenario can
    # land in neither, either, or both sections — timing never flips `changed_scenarios` and a
    # verdict/score change never implies a timing line.
    timing_changed = comparison.timing_changed_scenarios
    lines.append("")
    if not timing_changed:
        lines.append("No scenario timing changed beyond tolerance.")
    else:
        lines.append("Timing changes:")
        for delta in timing_changed:
            lines.append(f"[TIMING] {_format_timing_line(delta)}")
    return "\n".join(lines)
