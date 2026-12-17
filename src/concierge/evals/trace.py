"""The structured run trace — what the harness records, and what #51's assertion layer consumes.

Design goal (issue #50's scope): make questions like "did a hold precede this commit?", "which
tools ran in what order?", and "what did turn 3 reply?" answerable directly off this object, without
re-parsing LangGraph messages or re-running the scenario.

Shape, top to bottom:

- :class:`RunTrace` — one scripted conversation. Holds the ordered list of :class:`TurnTrace`,
  one per scripted caller input (a fresh utterance OR a gate resume — see ``TurnTrace.kind``).
- :class:`TurnTrace` — one turn: the caller input that drove it, every tool call observed in that
  turn (in call order, reads and writes both), any hold taken, any gate interrupt raised, its
  resolution if the NEXT turn resolved it, any commit that happened, and the assistant's final
  reply text (empty when the turn ends on an interrupt rather than a spoken reply).
- :class:`ToolCallTrace` — one tool call: its name and the INTENT arguments the model passed
  (never the out-of-band principal — that never appears in a tool call's args in the first place).
- :class:`HoldTrace` — one hold taken during a turn (hold_id, action, summary, expiry).
- :class:`GateInterruptTrace` — the interrupt payload raised when a write was held, plus how it was
  resolved (filled in on the turn that supplied the resume value, not the turn that raised it).
- :class:`CommitTrace` — one commit (i.e. a successful ``confirm`` resolution): the hold it
  consumed and the committed record's own type/ref, read back off the ``ToolMessage.artifact``
  ``confirm`` node attaches (mirrors what ``capabilities.confirm_hold`` returns).

All fields are plain data (dataclasses, per the ``Principal``/test-gate convention in this repo) —
no behaviour lives here. Convenience *queries* the assertion layer will likely want (e.g. "holds
before first commit") are deliberately NOT added yet; #51 owns the assertion vocabulary. This module
only has to make the underlying facts easy to walk.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class TurnKind(StrEnum):
    """How a scripted turn was fed into the graph.

    ``MESSAGE`` starts a fresh super-step with a caller utterance (``{"messages": [...]}``).
    ``RESUME`` answers a live gate interrupt (``Command(resume=...)``) — the graph's real resume
    contract (mirrors ``api/__init__.py::_stream_turn``'s ``pending_state.interrupts`` check).
    ``SAY`` is a script-only kind (#289): the caller's words, routed the way the app routes any
    turn — a resume when a gate interrupt is live, a fresh message otherwise. It replays a real
    call's lines without the author guessing which turn the model holds on. A recorded
    ``TurnTrace.kind`` is never ``SAY``: the runner records what the turn actually became.
    """

    MESSAGE = "message"
    RESUME = "resume"
    SAY = "say"


@dataclass(frozen=True)
class ToolCallTrace:
    """One tool call observed in a turn, in the order the model emitted it."""

    name: str
    # The model's INTENT arguments exactly as it supplied them (e.g. `service`, `start_at`,
    # `booking_ref`) — never a principal or any other out-of-band value, since those are never tool
    # arguments to begin with (tools/principal.py).
    args: dict[str, Any]
    tool_call_id: str
    # The tool's own text result (what the model reads back). Recorded for scenarios that need to
    # assert on a refusal's wording (e.g. FR-010's ownership refusal), not just that a call happened.
    result_content: str
    # Which of the turn's model passes emitted this call, 1-based (``TurnTrace.agent_passes``
    # counts them). 0 on a hand-built trace that never said. Read by ``--trace`` to show the calls
    # pass by pass.
    agent_pass: int = 0


@dataclass(frozen=True)
class HoldTrace:
    """A hold taken during a turn — the artifact a ``hold_*`` tool's ``ToolMessage.artifact`` carries."""

    hold_id: str
    action: str
    summary: str
    expires_at: str


@dataclass(frozen=True)
class GateInterruptTrace:
    """The confirm-gate pause raised by a held write, and how it was resolved.

    ``resolution`` and ``resolved_by_turn`` are ``None`` until a later scripted turn resumes this
    interrupt — a scenario that ends mid-conversation legitimately leaves an interrupt unresolved,
    and the trace records that honestly rather than inventing an answer.
    """

    hold_id: str
    action: str
    summary: str
    expires_at: str
    # The raw resume value the scripted conversation supplied to resolve this interrupt (e.g.
    # ``{"confirmed": True}`` or a spoken string like "yes please, book it"). ``None`` while
    # unresolved.
    resolution: Any = None
    # 1-based index into RunTrace.turns of the turn whose resume value resolved this interrupt.
    resolved_by_turn: int | None = None
    # The schedule clashes shown as cards with this readback, the first time each was shown in the
    # call (``ClashNote`` JSON; owner decision 2026-12-12, golden CL-05). Empty when none.
    clash_cards: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class CommitTrace:
    """A successful commit — the ``confirm`` node's write, read off its ``ToolMessage.artifact``."""

    hold_id: str
    action: str
    # The committed record's own reference (``Booking.booking_ref`` or
    # ``WaitlistEntry.waitlist_entry_id``) and its full JSON-mode dump, so a scenario can assert on
    # either without re-deriving one from the other.
    record_ref: str
    record: dict[str, Any]


@dataclass(frozen=True)
class UsageTrace:
    """Token usage for one model call, read straight off ``AIMessage.usage_metadata``.

    Recorded because pass/fail alone cannot answer "was this run worth what it cost" — the question
    a k=10 sweep provokes the moment it is paid for. A conversation's cost is dominated by the
    fixed prefix (system prompt + tool schemas) resent on EVERY call, so the interesting number is
    not per-conversation but per-model-call multiplied by how many calls a turn actually makes.

    ``cached_input_tokens`` is the portion the provider served from a cached prefix (0 when caching
    is off, as it is against the DeepSeek-compatible endpoint) — the single number that says
    whether ADR-0010's cached prefix is doing anything.

    Every field is a plain int and absent metadata degrades to zero: a provider that reports no
    usage must not crash a run (INV-001 — the harness never depends on optional provider detail).
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @staticmethod
    def from_message(message: Any) -> UsageTrace | None:
        """Read usage off one ``AIMessage``, or None when the provider reported none.

        ``usage_metadata`` is LangChain's normalised shape across providers; the cached-token count
        lives in its ``input_token_details`` sub-mapping where a provider reports one.
        """
        raw = getattr(message, "usage_metadata", None)
        if not raw:
            return None
        details = raw.get("input_token_details") or {}
        return UsageTrace(
            input_tokens=int(raw.get("input_tokens") or 0),
            output_tokens=int(raw.get("output_tokens") or 0),
            cached_input_tokens=int(details.get("cache_read") or 0),
        )


@dataclass
class TurnTrace:
    """Everything observed while driving one scripted caller input through the graph.

    Mutable (unlike the leaf trace types above): the runner fills this in incrementally as it walks
    one graph invocation's message updates, then appends the finished object to ``RunTrace.turns``.
    """

    turn_index: int  # 1-based position in the scripted conversation
    kind: TurnKind
    # The caller's utterance for a MESSAGE turn, or the raw resume value for a RESUME turn — always
    # what the scenario script supplied, never anything the runner invented.
    caller_input: Any
    tool_calls: list[ToolCallTrace] = field(default_factory=list)
    holds: list[HoldTrace] = field(default_factory=list)
    commits: list[CommitTrace] = field(default_factory=list)
    # Set when this turn's model pass raised a NEW confirm-gate interrupt (i.e. this turn is the one
    # that proposed the write, not the one that resolved it).
    interrupt_raised: GateInterruptTrace | None = None
    # True when this turn's resume value resolved a PREVIOUSLY pending interrupt from an earlier
    # turn (that earlier turn's ``interrupt_raised`` gets its ``resolution``/``resolved_by_turn``
    # filled in by the runner at that point).
    resolved_interrupt: bool = False
    # The assistant's final spoken/written reply for this turn. Empty when the turn ends on a fresh
    # interrupt rather than a reply (mirrors "a plain AIMessage yields a silent turn" from
    # local-fake-brain/fake_brain.py — the scripted model here always returns AIMessageChunk).
    assistant_reply: str = ""
    # True when the graph raised a NEW interrupt at the end of this turn (i.e. a write is now
    # pending and the next scripted turn is expected to resolve it).
    ended_on_interrupt: bool = False
    # Wall-clock duration of this turn's graph.ainvoke call, in seconds. Timed with
    # time.monotonic() (never datetime.now()) — the harness deliberately freezes the calendar
    # clock for scenario reproducibility (evals/run.py::pinned_clock), so a wall-clock reading
    # would be pinned and read as zero (A6/TC-002). Filled by the runner around the ainvoke seam
    # for both MESSAGE and RESUME turns.
    duration_seconds: float = 0.0
    # Number of times the "agent" graph node ran (i.e. distinct model calls) during this turn — one
    # per AIMessage/AIMessageChunk this turn's ainvoke produced, tool-calling or not. A turn that
    # calls no tools still makes exactly one pass (TC-004): zero, not absent.
    agent_passes: int = 0
    # Total tool calls made across every agent pass in this turn (len(tool_calls) counts distinct
    # calls the same way; this is the same number, recorded directly rather than derived, so it
    # reads as present-and-zero rather than absent for a no-tool turn — TC-004).
    tool_call_count: int = 0
    # The tier that served each of this turn's agent passes, in order ("fast"/"deep"), read off the
    # stamp the agent node puts on its reply (fast-deep-lane-routing FR-013). A reply carrying no
    # stamp adds nothing, so this is never longer than ``agent_passes``.
    tiers: list[str] = field(default_factory=list)
    # One entry per model call this turn made — a turn is NOT one call: every tool call costs
    # another round trip that resends the whole fixed prefix, which is why a 4-turn scenario can
    # make a dozen. Empty when the provider reports no usage metadata.
    usage: list[UsageTrace] = field(default_factory=list)
    # Every model call this turn actually made, counted at the model itself (``metrics.ModelMeter``)
    # rather than read off the messages: a draft the reply verifier threw away, a consent verdict and
    # a node LangGraph replayed on resume all leave no message behind, and all cost a call. ``None``
    # when the turn ran without a meter (concierge-agent-parity FR-014).
    model_calls: int | None = None
    # Prompt (input) tokens summed over those calls, from the usage metadata each response carried.
    # ``None`` — never an estimate — when any call reported none, or no meter was attached.
    prompt_tokens: int | None = None
    # The clock times and prices in ``assistant_reply`` that no tool result or caller message in the
    # thread supports (``brain.grounding.ungrounded_claims``), checked on every final reply whether
    # or not the in-graph verifier is on: what reached the caller unsupported (FR-014).
    unsupported_claims: list[str] = field(default_factory=list)
    # What the in-graph reply verifier flagged on this turn's reply, when it ran and re-drafted
    # (``graph.GROUNDING_MARK``). Empty when it was off or found nothing.
    verifier_flagged: list[str] = field(default_factory=list)
    # The shorten pass's rewrite of this turn's reply, when it asked one (``spoken.SHORTEN_MARK``):
    # ``{"kept": bool, "draft": str, "rewrite": str}``. ``None`` when no rewrite was asked. Recorded
    # so a triage sees what each rewrite did to the words (golden SD-03: a count left stale).
    shortened: dict[str, Any] | None = None
    # The prose-ask corrective pass's record when it fired on this turn (``spoken.PROSE_ASK_MARK``):
    # ``{"corrected": bool, "draft": str}``. ``None`` when it did not fire. Recorded so the grader
    # and triage can see whether a prose-ask rewrite ran and what draft triggered it (FX-21 (g)).
    prose_ask: dict[str, Any] | None = None
    # The caller-pick replacement's record when ``options_instead`` replaced the model's reply
    # (``caller_pick.OPTIONS_INSTEAD_MARK``): ``{"tool": str, "tool_call_id": str, "kind": str,
    # "draft": str}``. ``None`` when the model's own reply went out (FX-24).
    options_instead: dict[str, Any] | None = None
    # The text of every tool result this turn that answered a call from an EARLIER turn: on a
    # resume, ``confirm``'s answer to the held ``hold_*`` call — the commit sentence, the decline,
    # or why the commit was refused. ``--trace`` shows it as the gate's outcome.
    held_call_answers: list[str] = field(default_factory=list)
    # Each distinct caller-memory card (``brain/caller_memory.py``) the agent's prompt carried this
    # turn, in the order first seen, read off the prompt at the model (``metrics.ModelMeter``).
    # Empty when the card was off, had nothing to say, or the turn ran without a meter. Observed
    # only: the grading adapter turns it into a ``memory_card`` step, so the card counts as a
    # history read (G-D5, ``companions/grading.md``).
    memory_cards: list[str] = field(default_factory=list)
    # The ``claude_cli`` connector (FX-01), read at the model (``metrics.ModelMeter``): the CLI
    # turns each call took (a clean answer takes 2), and every call that needed another try, was
    # answered malformed or raised, with why. Empty on any other provider.
    cli_num_turns: list[int | None] = field(default_factory=list)
    connector_notes: list[dict[str, Any]] = field(default_factory=list)
    # The model error that ended this turn, when one did (``runner.ScenarioModelError``).
    error: str | None = None


@dataclass
class RunTrace:
    """One full scripted multi-turn conversation, start to finish."""

    scenario_name: str
    turns: list[TurnTrace] = field(default_factory=list)
    # Calibrated verdicts resolved BEFORE evaluation, keyed by (turn, question). Empty whenever the
    # judge is disabled, unconfigured, or reached no verdict — which is the default everywhere.
    #
    # They are carried on the trace rather than fetched during evaluation because `evaluate` is a
    # pure function of (assertion, trace) with no I/O (INV-004), and a judged assertion must not be
    # the one exception to that: it would make evaluation order-dependent, non-reproducible from a
    # stored trace, and impossible to re-run offline against a recorded run. Resolution happens
    # once, at the async boundary in `run.py`, in a single batched call.
    judged: dict[tuple[int, str], float] = field(default_factory=dict)
    # The identifier each handle a tool call carried stands for, read through THIS conversation's
    # handle map once the run is over (``run.py``). The model only ever sees handles (FR-017), so
    # a ``tool_args`` assertion on ``business_id`` means the identifier behind the handle it chose.
    # A handle missing here was never issued in this conversation and never matches anything.
    # Resolved before evaluation and carried here for the same reason as ``judged``.
    resolved_handles: dict[str, str] = field(default_factory=dict)
