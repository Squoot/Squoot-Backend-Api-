"""LangGraph conversation state for a concierge turn."""

from __future__ import annotations

from typing import Annotated, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class PendingConfirmation(TypedDict):
    """A held, side-effecting action awaiting the user's explicit yes (ADR-0008).

    Built by the ``gate`` node from the hold the backend issued — never from model free text, so
    what the user is asked to confirm is exactly what gets committed.
    """

    hold_id: str
    action: str
    summary: str
    expires_at: str
    # The tool call that produced the hold — the gate answers this id once the action resolves.
    tool_call_id: str
    # The business the hold names, as the backend resolved it. Not shown to the caller (the summary
    # already says it); kept so a commit whose own record has no business name (a waitlist entry)
    # can still name it in the confirmation (FR-019). Absent on checkpoints written before it existed.
    business_name: NotRequired[str | None]
    # The service name(s) the hold's own lines carried. Go's waitlist entry carries service ids and
    # never names, so this is where a committed waitlist entry gets the name the caller confirmed.
    # Absent on checkpoints written before it existed.
    service: NotRequired[str | None]
    # What the backend's prepayment quote said about a create hold, as the JSON form of
    # ``concierge.tools.contracts.Prepayment`` ({status: "due"|"none"|"unknown", due, currency,
    # total}), recorded before the readback was composed. Absent or None on every other action and
    # on checkpoints written before it existed. "Known prepaid" is ``status == "due"``; "unknown"
    # is a quote that could not be read and is never "nothing due".
    prepayment: NotRequired[dict | None]
    # True once the hold confirm itself refused ``prepayment_required``: the booking is prepaid
    # whatever any quote said, including a quote that could not be read (``prepayment`` is then
    # "unknown" and states no amount). Absent otherwise. With ``prepayment.status == "due"`` it is
    # what ``concierge.tools.prepaid.known_prepaid`` reads; neither is ever cleared in a turn.
    prepayment_required: NotRequired[bool]
    # When the hold starts (RFC 3339, with its offset) and the IANA zone that governs it, as the
    # hold carried them, so the approval request can name the time the caller agreed to. Absent
    # on a hold with no start (cancel, waitlist) and on checkpoints written before they existed.
    start_at: NotRequired[str | None]
    time_zone: NotRequired[str | None]
    # Set only with ``model_decides`` on (#286), where ``confirm`` judges ONE answer per run and
    # re-enters itself with the outcome recorded here, so a resume never re-judges an earlier
    # answer: how many answers were unclear (the cap), the reply the next interrupt speaks (an
    # answer to a question, or a re-ask), and that a yes to a prepaid hold sent the approval
    # request. Absent with the flag off and on checkpoints written before they existed.
    judged_unclear: NotRequired[int]
    judged_reply: NotRequired[str | None]
    approval_requested: NotRequired[bool]
    # The schedule clashes whose card goes out with this readback (``ClashNote`` in JSON form; the
    # first time each is shown in the call). Absent when there are none (owner decision 2026-12-12).
    clash_cards: NotRequired[list[dict]]
    # What this readback said and showed of its clashes (hashed marks), stamped by ``confirm`` on
    # its answer to the hold's tool call (``brain/clashes.py``). Absent when there are none.
    clash_record: NotRequired[dict]


class ConciergeState(TypedDict):
    """State threaded through the graph.

    ``messages`` accumulates the conversation (the reducer appends) and is bounded by the ``trim``
    node at the graph's entry point — see ``brain/context.py``. Nothing else may remove a message:
    the trim knows which ones the confirm gate still needs.

    The verified ``Principal`` is NOT in state — it travels out-of-band in the ``RunnableConfig`` so
    the model can never see or forge it, and so it never lands in a checkpoint (FR-011).
    Slot-filling scratch (resolved service/date/staff) lands here as the graph develops.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    # Set while a hold awaits the user's yes/no; cleared once resolved.
    pending_confirmation: PendingConfirmation | None
