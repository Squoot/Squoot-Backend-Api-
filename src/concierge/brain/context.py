"""Bounding the conversation history (D1).

``ConciergeState.messages`` uses the ``add_messages`` reducer and nothing in the graph ever removed a
message, so a thread grew for as long as its ``session_id`` was reused — and the client chooses that,
so "forever" is a shape the service has to survive.

That costs twice. The visible cost is prompt size: every turn re-sends the whole history, so TTFT and
input price climb turn over turn until the context window overflows outright. The less visible one is
the checkpoint — LangGraph serialises the *entire* state to Redis on every super-step, and a turn is
three or more super-steps, so an oversized history is paid several times per turn in write latency on
the service whose stated constraint is ≤800ms to first audio. Trimming durably (the ``trim`` node
emits ``RemoveMessage``) is what addresses the second one; trimming only at the model call site would
have left it untouched.

**Trimming, not summarising.** A summary would mean a model call on the overflow turn — worst exactly
where latency matters most — to preserve turns from a thread that has been running for weeks. What
makes "book my usual" work is a profile read (D3) and learned preferences (P4), not turn four of a
month-old session. If a genuine need for a summary appears, it belongs in state next to
``pending_confirmation`` and injected after the system prompt; this module is the place it would go.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately

if TYPE_CHECKING:
    from collections.abc import Collection

    from langchain_core.messages import AnyMessage

__all__ = ["answer_unanswered_tool_calls", "select_history"]

_UNANSWERED_RESULT = (
    "Not run: the turn was cut off before this finished, so nothing came of it. Call it again if "
    "it is still needed."
)

# FR-045 (concierge-calendar-write): a calendar write is not held, so a cut run may have SENT it
# before it stopped. Its stand-in never says nothing came of it, and never invites a blind resend
# (a new call is a new uid, so a second item).
_UNANSWERED_WRITE_RESULT = (
    "Outcome unknown: the turn was cut off after this calendar change was asked for and before "
    "its answer arrived, so whether it went in is unknown. Do not call it again yet: tell the "
    "caller you could not confirm it, and read their calendar to see whether it is there."
)


def answer_unanswered_tool_calls(
    messages: list[AnyMessage],
    *,
    protected_tool_call_ids: Collection[str] = (),
    outcome_unknown_tools: Collection[str] = (),
) -> list[AnyMessage]:
    """``messages`` with a stand-in result after every tool call nothing ever answered (P5).

    A run cut between saving the model's tool calls and saving their results leaves calls with no
    ``ToolMessage``, and the Converse API refuses every later call on that thread — the caller hears
    "the concierge hit an error" on every turn after. The API no longer cuts runs (``api/turns.py``),
    but a process that dies mid-tool still can, so the history is mended where it is sent: for the
    model only, never in the checkpoint, which keeps what really happened.

    Only calls with NO answer get one, so none is ever answered twice. ``protected_tool_call_ids``
    are left alone: a held write whose answer is ``confirm``'s to give. A call to one of
    ``outcome_unknown_tools`` — a write that runs unheld and may have been sent before the cut —
    is answered "outcome unknown", never "nothing came of it" (FR-045). Returns ``messages``
    itself when nothing is missing.
    """
    mended: list[AnyMessage] = []
    open_ids: list[str] = []
    names: dict[str, str] = {}

    def close_open() -> None:
        mended.extend(
            ToolMessage(
                content=(
                    _UNANSWERED_WRITE_RESULT
                    if names.get(call_id) in outcome_unknown_tools
                    else _UNANSWERED_RESULT
                ),
                tool_call_id=call_id,
            )
            for call_id in open_ids
            if call_id not in protected_tool_call_ids
        )
        open_ids.clear()

    for message in messages:
        if isinstance(message, ToolMessage):
            if message.tool_call_id in open_ids:
                open_ids.remove(message.tool_call_id)
        else:
            close_open()
            if isinstance(message, AIMessage):
                # A call whose arguments did not parse sits in ``invalid_tool_calls``, yet goes
                # back to the provider as one of the assistant's calls all the same.
                for call in [*message.tool_calls, *message.invalid_tool_calls]:
                    call_id = call["id"]
                    if call_id and call_id not in open_ids:
                        open_ids.append(call_id)
                        names[call_id] = call["name"] or ""
        mended.append(message)
    close_open()
    return mended if len(mended) != len(messages) else messages


def _protected_from(messages: list[AnyMessage], tool_call_ids: Collection[str]) -> int:
    """Index of the earliest message that must survive because a gate is pending.

    When the gate holds a write, the ``AIMessage`` carrying that tool call is deliberately left
    *unanswered* until ``confirm`` answers it — that is what makes the two-phase commit structural
    rather than advisory. Trimming it away would leave ``confirm`` emitting a ``ToolMessage`` against
    a ``toolUse`` block that no longer exists in the history, which real Bedrock rejects on the next
    model call: the confirm gate would break precisely on the longest conversations.
    """
    if not tool_call_ids:
        return len(messages)
    for index, message in enumerate(messages):
        if isinstance(message, AIMessage) and any(
            call.get("id") in tool_call_ids for call in message.tool_calls
        ):
            return index
        if isinstance(message, ToolMessage) and message.tool_call_id in tool_call_ids:
            return index
    return len(messages)


def _last_human_index(messages: list[AnyMessage]) -> int:
    """Index of the most recent ``HumanMessage`` — the floor below which nothing is dropped."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return index
    return 0


def select_history(
    messages: list[AnyMessage],
    *,
    budget_tokens: int,
    protected_tool_call_ids: Collection[str] = (),
) -> list[AnyMessage]:
    """The suffix of ``messages`` to keep. Always a suffix, never a filtered subset.

    Delegates the cut to ``trim_messages(strategy="last", start_on="human")``, which lands on turn
    boundaries and so never orphans a ``ToolMessage`` from the ``AIMessage`` that called it — the
    Converse API pair invariant this graph depends on, satisfied by construction rather than by a
    repair pass afterwards.

    Two things ``trim_messages`` does not know about, and the reason this wrapper exists:

    1. **It returns nothing at all when the budget cannot fit even the last turn.** An empty history
       is a Bedrock ``ValidationException``, and functionally it would discard the message the user
       just sent. The cut is floored at the last ``HumanMessage`` so the current turn always
       survives — an over-budget turn is the correct failure, an erased one is not.
    2. **It knows nothing about a held tool call.** See ``_protected_from``.

    Token counting is ``count_tokens_approximately`` on purpose: this is a budget, not billing, and
    a real tokenizer would put a model download (or a network call) in the hot path to answer a
    question whose answer only has to be roughly right.
    """
    if budget_tokens <= 0 or not messages:
        return messages

    kept = trim_messages(
        messages,
        max_tokens=budget_tokens,
        token_counter=count_tokens_approximately,
        strategy="last",
        start_on="human",
        include_system=False,
        allow_partial=False,
    )

    if kept:
        head_id = kept[0].id
        # Recover the cut as an index into the original list rather than trusting object identity:
        # the clamps below operate on positions, and an unrecognised head means "keep everything",
        # which is the safe direction to be wrong in.
        cut = next((i for i, message in enumerate(messages) if message.id == head_id), 0)
    else:
        cut = len(messages)

    cut = min(cut, _protected_from(messages, protected_tool_call_ids), _last_human_index(messages))
    return messages[cut:]
