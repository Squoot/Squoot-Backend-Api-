"""Drives a scripted multi-turn conversation through the REAL production graph.

``build_graph`` (``brain/graph.py``) is called exactly as production calls it — real tool catalog
(``build_tools``), real confirm gate (``gate``/``confirm`` nodes), real system prompt
(``system_message``) — with only the backend (``StubBackend``) and the model (a scripted
``model_factory``) substituted (INV-002). This module adapts to that graph; it must never reach into
``concierge.brain`` or ``concierge.tools`` to change how either behaves.

Resume contract (mirrors ``api/__init__.py::_stream_turn`` exactly, per the harness's own
instructions): before feeding a scripted turn to the graph, check ``graph.aget_state(config)`` for a
live interrupt. If one is pending, the turn's input becomes the ``Command(resume=...)`` value — never
a fresh ``{"messages": [...]}`` super-step, which would strand the held write rather than answer it.
Otherwise the turn starts a fresh super-step with a ``HumanMessage``.

No network, ever (INV-001): the only backend in play is ``StubBackend``, and the only model in play
is whatever scripted ``model_factory`` the caller supplies — this module never constructs an HTTP or
AWS client itself.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from concierge.config import MODEL_TIER_METADATA_KEY
from concierge.evals.trace import (
    CommitTrace,
    GateInterruptTrace,
    HoldTrace,
    RunTrace,
    ToolCallTrace,
    TurnKind,
    TurnTrace,
    UsageTrace,
)

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

    from concierge.evals.metrics import ModelMeter

#: The mark the agent node puts on a reply its verifier re-drafted (``brain/graph.py``'s
#: ``GROUNDING_MARK``), restated here so the runner reads it without importing the graph module.
GROUNDING_MARK = "concierge_grounding"
#: The shorten pass's mark on a reply it asked a rewrite for (``spoken.SHORTEN_MARK``), restated
#: for the same reason.
SHORTEN_MARK = "concierge_shortened"
#: The prose-ask corrective pass's mark on a reply it retried (``spoken.PROSE_ASK_MARK``), restated
#: for the same reason (FX-21 (g)).
PROSE_ASK_MARK = "concierge_prose_ask"
#: The caller-pick guard's mark on a reply it replaced with the options
#: (``caller_pick.OPTIONS_INSTEAD_MARK``), restated for the same reason (FX-24).
OPTIONS_INSTEAD_MARK = "concierge_options_instead"
#: Optional list in ``config["configurable"]`` where ``brain/graph.py::_hold_question_reply``
#: appends read tool calls and results run while a hold stays open (FX-10, PT-05), restated here
#: so the runner observes them without importing the graph module.
HOLD_QUESTION_TOOLS_CONFIG_KEY = "concierge_hold_question_tools"


@dataclass(frozen=True)
class ScriptedTurn:
    """One entry in a scripted conversation.

    ``kind`` decides how ``content`` is delivered to the graph:

    - ``MESSAGE`` — ``content`` is the caller's utterance (a plain string); becomes
      ``HumanMessage(content=content)`` in a fresh super-step.
    - ``RESUME`` — ``content`` is the raw resume value (e.g. ``{"confirmed": True}`` or a spoken
      string like ``"yes please, book it"``); becomes ``Command(resume=content)``. The scenario
      author declares intent explicitly rather than the runner guessing from state, so a scenario
      that expects an interrupt to be pending but finds none is a scenario bug the runner surfaces
      immediately rather than silently reinterpreting.
    - ``SAY`` — ``content`` is the caller's words, delivered the way the app delivers any turn
      (``api/__init__.py`` routes every incoming turn to a live interrupt): as ``RESUME`` when a
      gate interrupt is pending, as ``MESSAGE`` otherwise (#289). For replaying a real call's
      lines, where the author cannot know which turn the model holds on. It can never raise
      :class:`ScenarioScriptError`, so a scenario that must hold at a given turn uses the two
      explicit kinds instead.
    """

    kind: TurnKind
    content: Any


def scripted_message(text: str) -> ScriptedTurn:
    """A fresh caller utterance."""
    return ScriptedTurn(TurnKind.MESSAGE, text)


def scripted_resume(answer: Any) -> ScriptedTurn:
    """A gate resume — answers whatever interrupt is currently pending on the thread."""
    return ScriptedTurn(TurnKind.RESUME, answer)


def scripted_say(text: str) -> ScriptedTurn:
    """The caller's words, routed as the app routes them: a resume if a hold is open, else a
    message."""
    return ScriptedTurn(TurnKind.SAY, text)


class ScenarioScriptError(RuntimeError):
    """Raised when a scripted turn's ``kind`` does not match the graph's actual interrupt state.

    This is a bug in the SCENARIO SCRIPT (or the harness's understanding of it), not something the
    graph or the assertion layer should have to paper over — a ``RESUME`` turn with nothing pending
    would otherwise silently become a confusing fresh message, and a ``MESSAGE`` turn while an
    interrupt IS pending would strand the held write (the exact bug the resume contract above exists
    to avoid).

    Carries the ``trace`` of every turn that completed BEFORE the mismatch and the 1-based
    ``turn_index`` of the scripted turn that could not run. Without these the failure is
    undiagnosable after the fact (#75): the interesting evidence — what the model said and called
    in the turn that was supposed to leave an interrupt pending — lives in those completed turns,
    and a bare exception would drop it on the floor.
    """

    def __init__(self, message: str, *, trace: RunTrace, turn_index: int) -> None:
        super().__init__(message)
        self.trace = trace
        self.turn_index = turn_index


class ScenarioModelError(RuntimeError):
    """A model call raised and ended the conversation mid-turn (the meter saw it raise): the
    connector gave no answer
    after its retries (``claude_cli.CliCallError``), a provider error, a timeout (FX-01).

    Not a failure of the agent: nothing the model decided was heard. The eval reports the
    repetition as an error to re-run, never as a pass or a fail. Carries the ``trace`` of the
    turns that completed plus the one that raised (its ``error`` set) and that turn's index.
    """

    def __init__(self, message: str, *, trace: RunTrace, turn_index: int) -> None:
        super().__init__(message)
        self.trace = trace
        self.turn_index = turn_index


async def run_scenario(
    graph: CompiledStateGraph,
    config: RunnableConfig,
    turns: list[ScriptedTurn],
    scenario_name: str = "",
    *,
    stop_after_commit: bool = False,
    meter: ModelMeter | None = None,
) -> RunTrace:
    """Drive ``turns`` through ``graph`` in order, recording a :class:`RunTrace`.

    ``config`` must carry ``configurable.thread_id`` and the out-of-band principal
    (``tools.principal.PRINCIPAL_CONFIG_KEY``), exactly as a real caller's config would — the graph
    fails closed without one (``graph.py::_principal``).

    ``stop_after_commit`` ends the conversation after the first turn that commits (#289): a replayed
    call's later lines answered a conversation that, once the goal is reached, no longer happened.

    ``meter`` (concierge-agent-parity FR-014), when given, is the :class:`ModelMeter` the graph's
    model factory was wrapped in: each turn's ``model_calls`` and ``prompt_tokens`` are the calls it
    saw while that turn ran, and ``memory_cards`` the caller-memory cards their prompts carried.
    Every final reply is checked for unsupported claims either way.
    """
    from concierge.brain.grounding import ungrounded_claims

    trace = RunTrace(scenario_name=scenario_name)
    # The interrupt raised most recently and not yet resolved — carried across the loop so a RESUME
    # turn can fill in its resolution once the graph confirms it actually resolved. Paired with the
    # TurnTrace that raised it so that trace's `interrupt_raised` can be updated in place.
    pending: tuple[TurnTrace, GateInterruptTrace] | None = None
    seen_messages = 0  # count of messages already accounted for in a prior turn

    for i, scripted in enumerate(turns, start=1):
        state_before = await graph.aget_state(config)
        interrupt_live = bool(state_before.interrupts)
        kind = scripted.kind
        if kind is TurnKind.SAY:
            kind = TurnKind.RESUME if interrupt_live else TurnKind.MESSAGE

        if kind is TurnKind.RESUME and not interrupt_live:
            raise ScenarioScriptError(
                f"turn {i} is a RESUME but no gate interrupt is pending on this thread",
                trace=trace,
                turn_index=i,
            )
        if kind is TurnKind.MESSAGE and interrupt_live:
            raise ScenarioScriptError(
                f"turn {i} is a MESSAGE but a gate interrupt is already pending — resume it "
                "instead of starting a fresh turn (this would strand the held write)",
                trace=trace,
                turn_index=i,
            )

        turn = TurnTrace(turn_index=i, kind=kind, caller_input=scripted.content)

        result: dict[str, Any]
        # time.monotonic(), never datetime.now(): the harness freezes the calendar clock for
        # scenario reproducibility (evals/run.py::pinned_clock patches capabilities.datetime), so a
        # wall-clock reading here would be pinned and read as zero (A6/TC-002).
        started_at = time.monotonic()
        calls_before = meter.mark() if meter is not None else 0
        hold_question_calls: list[dict[str, Any]] = []
        turn_config: RunnableConfig = {
            **config,
            "configurable": {
                **(config.get("configurable") or {}),
                HOLD_QUESTION_TOOLS_CONFIG_KEY: hold_question_calls,
            },
        }
        try:
            if kind is TurnKind.MESSAGE:
                result = await graph.ainvoke(
                    {"messages": [HumanMessage(content=scripted.content)]}, config=turn_config
                )
            else:
                result = await graph.ainvoke(Command(resume=scripted.content), config=turn_config)
        except Exception as exc:
            # Only a model call that raised makes the repetition an error to re-run; anything
            # else (a harness or tool bug) still stops the run loudly.
            if meter is None:
                raise
            turn.duration_seconds = time.monotonic() - started_at
            _measure_turn(turn, meter, calls_before)
            if not any("error" in note for note in turn.connector_notes):
                raise
            turn.error = f"{type(exc).__name__}: {str(exc)[:500]}"
            trace.turns.append(turn)
            raise ScenarioModelError(
                f"turn {i}: a model call raised ({turn.error})", trace=trace, turn_index=i
            ) from exc
        turn.duration_seconds = time.monotonic() - started_at
        if meter is not None:
            _measure_turn(turn, meter, calls_before)

        # Walk only the messages this invocation actually added, in order, to attribute tool calls
        # / results / the reply to THIS turn rather than replaying the whole history every time.
        all_messages: list[Any] = result.get("messages", [])
        new_messages = all_messages[seen_messages:]
        seen_messages = len(all_messages)

        tool_calls_by_id: dict[str, ToolCallTrace] = {}
        # Where in the thread the reply this turn ends on sits: what came before it is what the
        # reply could lean on (the grounding check below).
        reply_at: int | None = None
        for offset, message in enumerate(new_messages):
            # Usage is read off EVERY AIMessage, tool-calling or not: each one is a separate model
            # call that resent the whole fixed prefix, and the tool-calling ones are precisely the
            # extra round trips that make a turn cost several times a single call.
            if isinstance(message, AIMessage | AIMessageChunk):
                # One "agent" graph-node execution per AI message this turn produced — tool-calling
                # or not (a no-tool turn still makes exactly one pass, TC-004).
                turn.agent_passes += 1
                tier = message.response_metadata.get(MODEL_TIER_METADATA_KEY)
                if isinstance(tier, str):
                    turn.tiers.append(tier)
                usage = UsageTrace.from_message(message)
                if usage is not None:
                    turn.usage.append(usage)
                prose = message.additional_kwargs.get(PROSE_ASK_MARK)
                if isinstance(prose, dict):
                    turn.prose_ask = dict(prose)
                replaced = message.additional_kwargs.get(OPTIONS_INSTEAD_MARK)
                if isinstance(replaced, dict):
                    turn.options_instead = dict(replaced)
            if isinstance(message, AIMessage) and message.tool_calls:
                turn.tool_call_count += len(message.tool_calls)
                for call in message.tool_calls:
                    call_id = call["id"] or ""
                    tool_calls_by_id[call_id] = ToolCallTrace(
                        name=call["name"],
                        args=dict(call.get("args") or {}),
                        tool_call_id=call_id,
                        result_content="",  # filled in below once the matching ToolMessage arrives
                        agent_pass=turn.agent_passes,
                    )
            elif isinstance(message, ToolMessage):
                _record_tool_result(turn, tool_calls_by_id, message)
            elif isinstance(message, AIMessage | AIMessageChunk) and not message.tool_calls:
                text = str(message.text)
                if text:
                    turn.assistant_reply = text
                    reply_at = len(all_messages) - len(new_messages) + offset
                    mark = message.additional_kwargs.get(GROUNDING_MARK)
                    turn.verifier_flagged = (
                        [str(c) for c in mark.get("flagged", [])] if isinstance(mark, dict) else []
                    )
                    rewrite = message.additional_kwargs.get(SHORTEN_MARK)
                    turn.shortened = dict(rewrite) if isinstance(rewrite, dict) else None

        turn.tool_calls = list(tool_calls_by_id.values())
        if hold_question_calls:
            # Read tool calls run inside ``confirm``'s ``_hold_question_reply`` loop never join
            # ``state["messages"]`` (the held write's tool_call_id stays unanswered until the
            # gate resolves), so the runner merges them here for the trace, adapter and judge.
            base_pass = turn.agent_passes
            for entry in hold_question_calls:
                turn.tool_calls.append(
                    ToolCallTrace(
                        name=str(entry["name"]),
                        args=dict(entry.get("args") or {}),
                        tool_call_id=str(entry.get("tool_call_id") or ""),
                        result_content=str(entry.get("result_content") or ""),
                        agent_pass=base_pass + int(entry.get("agent_pass") or 0),
                    )
                )
            turn.tool_call_count += len(hold_question_calls)

        # A commit is recognised the same way `graph.py::confirm` marks one: the ToolMessage named
        # "confirm_hold" carrying the committed record on `.artifact` (never re-derived from prose).
        for message in new_messages:
            if (
                isinstance(message, ToolMessage)
                and getattr(message, "name", None) == "confirm_hold"
                and isinstance(message.artifact, dict)
            ):
                record = message.artifact
                record_ref = str(record.get("booking_ref") or record.get("waitlist_entry_id") or "")
                held_action = pending[1].action if pending else ""
                held_id = pending[1].hold_id if pending else ""
                turn.commits.append(
                    CommitTrace(
                        hold_id=held_id, action=held_action, record_ref=record_ref, record=record
                    )
                )

        # This turn's RESUME may have resolved the interrupt raised by an earlier turn — fill that
        # earlier turn's resolution in now that the graph has told us the outcome (rather than
        # guessing from the resume value's classification, which is the graph's job, not this one's).
        if kind is TurnKind.RESUME and pending is not None:
            raiser_turn, raised = pending
            state_after = await graph.aget_state(config)
            state_values: dict[str, Any] = state_after.values or {}
            current_pending: dict[str, Any] | None = state_values.get("pending_confirmation")
            still_same_hold = (
                current_pending is not None and current_pending.get("hold_id") == raised.hold_id
            )
            if not still_same_hold:
                raiser_turn.interrupt_raised = GateInterruptTrace(
                    hold_id=raised.hold_id,
                    action=raised.action,
                    summary=raised.summary,
                    expires_at=raised.expires_at,
                    resolution=scripted.content,
                    resolved_by_turn=i,
                    clash_cards=raised.clash_cards,
                )
                turn.resolved_interrupt = True
                pending = None
            # else: still the SAME hold pending (e.g. an UNCLEAR answer looped the interrupt in
            # place) — leave `pending` as-is; a later turn may yet resolve it.

        # Did THIS turn raise a fresh interrupt? Compare the live interrupt's hold_id against what
        # was pending before this turn ran, so an unclear-answer re-loop of an EXISTING interrupt is
        # not mistaken for a new one.
        if "__interrupt__" in result:
            payload_value = result["__interrupt__"][0].value
            new_hold_id = payload_value.get("hold_id")
            already_pending_id = pending[1].hold_id if pending else None
            if new_hold_id != already_pending_id:
                cards = payload_value.get("clash_cards")
                raised = GateInterruptTrace(
                    hold_id=payload_value["hold_id"],
                    action=payload_value["action"],
                    summary=payload_value["summary"],
                    expires_at=payload_value["expires_at"],
                    clash_cards=tuple(c for c in cards or [] if isinstance(c, dict)),
                )
                turn.interrupt_raised = raised
                turn.ended_on_interrupt = True
                pending = (turn, raised)
            else:
                turn.ended_on_interrupt = True
                # An unclear answer looped the gate: the side reply rides the interrupt as
                # ``assistant_reply`` and is what every client says in place of the summary, but no
                # AIMessage carries it, so without this a reply invented at the gate (dev call
                # d3a55502: "Tuesday's the only closed day") was invisible to every assertion.
                side_reply = payload_value.get("assistant_reply")
                if isinstance(side_reply, str) and side_reply and not turn.assistant_reply:
                    turn.assistant_reply = side_reply

        # Holds observed in this turn. A write that is HELD (the common case) never gets its own
        # ToolMessage in this turn at all — `gate` deliberately leaves the held call's tool_call_id
        # unanswered; only `confirm` answers it, later, once the user's decision is known (see
        # graph.py::gate's NOTE). So the held hold's data comes from the interrupt payload itself,
        # which the gate constructs directly from the same artifact. A write that was immediately
        # REFUSED (unanchored-clock backstop, a second write in the same batch) DOES get an ordinary
        # ToolMessage but carries no `hold_id` artifact — excluded here because it was never
        # actually held, which the artifact-based check below still correctly skips.
        if turn.interrupt_raised is not None:
            raised = turn.interrupt_raised
            turn.holds.append(
                HoldTrace(
                    hold_id=raised.hold_id,
                    action=raised.action,
                    summary=raised.summary,
                    expires_at=raised.expires_at,
                )
            )

        # FR-014: what reached the caller unsupported, whether or not the in-graph verifier ran. The
        # evidence is the thread up to the reply (a gate's side reply has no message of its own,
        # so it leans on the whole thread so far).
        if turn.assistant_reply:
            evidence = list(all_messages[:reply_at] if reply_at is not None else all_messages)
            if hold_question_calls:
                evidence.extend(
                    ToolMessage(
                        content=str(entry.get("result_content") or ""),
                        tool_call_id=str(entry.get("tool_call_id") or ""),
                    )
                    for entry in hold_question_calls
                )
            turn.unsupported_claims = [
                c.text for c in ungrounded_claims(turn.assistant_reply, evidence)
            ]

        trace.turns.append(turn)
        if stop_after_commit and turn.commits:
            break

    return trace


def _measure_turn(turn: TurnTrace, meter: ModelMeter, mark: int) -> None:
    """What the meter saw of the calls since ``mark``, onto ``turn``."""
    turn.model_calls, turn.prompt_tokens = meter.since(mark)
    turn.memory_cards = meter.cards_since(mark)
    turn.cli_num_turns, turn.connector_notes = meter.connector_since(mark)


def _record_tool_result(
    turn: TurnTrace, tool_calls_by_id: dict[str, ToolCallTrace], message: ToolMessage
) -> None:
    """Attach a ToolMessage's text result to the ToolCallTrace it answers, when that call happened
    in this same turn. A ToolMessage answering an EARLIER turn's held call (i.e. ``confirm``'s
    answer to the original ``hold_*`` call once the user says yes) has no matching entry here — that
    call already has its own :class:`ToolCallTrace` in the turn that raised it; its text goes to
    ``turn.held_call_answers`` instead.
    """
    call_id = message.tool_call_id
    existing = tool_calls_by_id.get(call_id)
    if existing is None:
        turn.held_call_answers.append(str(message.content))
        return
    tool_calls_by_id[call_id] = ToolCallTrace(
        name=existing.name,
        args=existing.args,
        tool_call_id=existing.tool_call_id,
        result_content=str(message.content),
        agent_pass=existing.agent_pass,
    )
