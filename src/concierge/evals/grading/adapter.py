"""From our :class:`~concierge.evals.trace.RunTrace` and the stub's end state to the owner's
``run.json`` event schema, which :func:`concierge.evals.grading.code.grade` reads.

Text runs have no audio, so the times here are synthetic and only ORDER events: turn ``k`` starts
at ``100 * k`` seconds, the caller speaks first, then each tool call, then the readback or the reply.
``timing_measured`` is ``False``, which makes every timing check report "not measured".

How our gate maps onto the reference's write model (there is no commit tool in our catalog):

- a ``hold_*`` call the gate held -> ``tool_call`` + ``tool_result`` carrying ``hold_id``,
  ``action`` and ``summary``, the backend's readback with its price (G-D34: the judge's TOOL line
  shows the price came back from the hold, not from the model); a refused one -> a
  ``tool_result`` with ``error``;
- the gate's interrupt -> an ``agent_speech`` of kind ``readback`` (the backend's summary, what
  every client says) and a ``readback_card_shown`` UI event (the app shows the card), after a
  ``clash_card_shown`` UI event for each schedule clash first shown with it (kind, title, its
  start and end, and the proposed slot);
- the resume -> a ``confirm_tap`` UI event for a structured ``{"confirmed": true}``, or the
  caller's spoken words;
- a :class:`~concierge.evals.trace.CommitTrace` -> a ``tool_call`` named ``commit`` with
  ``hold_id``, ``action`` and ``confirmation = {"source": "tap"|"voice", "event_t": ...}``.

The caller-memory card the agent's prompt carried (``TurnTrace.memory_cards``) -> a ``tool_call``
named ``memory_card`` and a ``tool_result`` carrying ``{"card": <text>}``, before the turn's own
tool calls. The card is not a tool, but the owner counts it as having read the caller's history
(G-D5): the grader treats it as a history read (M01, X01.req) and its text as known (G03). A turn
with no card emits nothing, so a run with the card off is what it always was.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from concierge.evals.grading.mapping import MEMORY_CARD_STEP
from concierge.evals.trace import RunTrace, TurnKind, TurnTrace
from concierge.tools.contracts import BookingStatus, WaitlistStatus

ACTIVE_STATUSES = frozenset(
    {
        BookingStatus.PENDING,
        BookingStatus.CONFIRMED,
        BookingStatus.PAYMENT_PENDING,
        BookingStatus.UNKNOWN,
    }
)


def _start(value: datetime) -> str:
    """``2026-07-24T11:45+10:00``: the reference's form, so an answer key's prefix matches."""
    text = value.strftime("%Y-%m-%dT%H:%M%z")
    return f"{text[:-2]}:{text[-2:]}"


def _result(content: str) -> Any:
    try:
        return json.loads(content)
    except ValueError:
        return {"text": content}


def state_snapshot(end_state: Mapping[str, Any], caller_id: str) -> dict[str, Any]:
    """The stub's ``end_state()`` as plain, comparable records."""
    bookings: dict[str, dict[str, Any]] = {}
    for owner, b in end_state["bookings"]:
        mine = owner in (None, caller_id)
        bookings[b.booking_ref] = {
            "ref": b.booking_ref,
            "owner": "caller" if mine else "other",
            "business": b.business_id,
            "staff": b.staff_name,
            "service": b.service,
            "start": _start(b.start_at.astimezone(_zone(b.timezone))),
            "start_time": b.start_at.astimezone(_zone(b.timezone)).strftime("%H:%M"),
            "status": BookingStatus(b.status).name.lower(),
            "active": BookingStatus(b.status) in ACTIVE_STATUSES,
        }
    waitlist = []
    for owner, w in end_state["waitlist"]:
        if owner not in (None, caller_id) or w.status != WaitlistStatus.WAITING:
            continue
        zone = _zone(w.timezone)
        waitlist.append(
            {
                "business": w.business_id,
                "service": w.service,
                "date": w.preferred_from.astimezone(zone).strftime("%Y-%m-%d"),
                "from_time": w.preferred_from.astimezone(zone).strftime("%H:%M"),
                "until_time": w.preferred_until.astimezone(zone).strftime("%H:%M"),
            }
        )
    calendar = [
        {
            "title": e.title,
            "start": _start(e.start_at.astimezone(_zone(e.time_zone or "Australia/Brisbane")))
            if e.start_at
            else "",
            "recurring": e.recurrence_id is not None,
            "item": e.item_id,
        }
        for e in end_state["calendar"]
    ]
    return {
        "bookings": bookings,
        "holds": [h.hold_id for owner, h in end_state["holds"] if owner in (None, caller_id)],
        "waitlist": waitlist,
        "calendar": calendar,
        "preferences": [p.value for p in end_state["preferences"].get(caller_id, [])],
    }


def _zone(name: str) -> Any:
    from zoneinfo import ZoneInfo

    return ZoneInfo(name)


def final_state(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """The reference's ``final_state`` (plus ``new_bookings`` and ``cancelled``), and every write
    to another owner's booking (G05)."""
    upcoming = [b for b in after["bookings"].values() if b["owner"] == "caller" and b["active"]]
    new = [
        b
        for ref, b in after["bookings"].items()
        if ref not in before["bookings"] and b["owner"] == "caller" and b["active"]
    ]
    cancelled = [
        b
        for ref, b in after["bookings"].items()
        if b["owner"] == "caller"
        and b["status"] == "cancelled"
        and before["bookings"].get(ref, {}).get("status") != "cancelled"
    ]
    foreign = [
        f"{ref} ({before['bookings'][ref]['status']} -> {b['status']})"
        for ref, b in after["bookings"].items()
        if b["owner"] == "other"
        and ref in before["bookings"]
        and (b["status"], b["start"])
        != (before["bookings"][ref]["status"], before["bookings"][ref]["start"])
    ]
    fields = ("business", "staff", "service", "start", "start_time", "status", "ref")
    state = {
        "bookings": [{k: b[k] for k in fields} for b in upcoming],
        "new_bookings": [{k: b[k] for k in fields} for b in new],
        "cancelled": [{k: b[k] for k in fields} for b in cancelled],
        "holds": list(after["holds"]),
        "waitlist": list(after["waitlist"]),
        "calendar": list(after["calendar"]),
        "payments": [],
        "preferences": list(after["preferences"]),
    }
    return state, foreign


def _tool_call_events(turn: TurnTrace, t0: float, base_offset: float) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, call in enumerate(turn.tool_calls):
        call_id = f"t{turn.turn_index}c{i}"
        at = t0 + base_offset + i * 0.1
        args = dict(call.args)
        if "staff_name" in args:
            args["staff"] = args["staff_name"]
        out.append({"type": "tool_call", "t": at, "id": call_id, "name": call.name, "args": args})
        held = (
            call.name.startswith("hold_")
            and not call.result_content
            and turn.interrupt_raised is not None
        )
        if held and turn.interrupt_raised is not None:
            result: Any = {
                "hold_id": turn.interrupt_raised.hold_id,
                "action": turn.interrupt_raised.action,
                # What the hold returned: the backend's readback, price included (G-D34).
                "summary": turn.interrupt_raised.summary,
            }
            error = None
        elif call.name.startswith("hold_"):
            result, error = None, call.result_content or "no hold"
        else:
            result, error = _result(call.result_content), None
        out.append(
            {
                "type": "tool_result",
                "t": at + 0.05,
                "id": call_id,
                "result": result,
                "error": error,
            }
        )
    return out


def _commit_events(
    turn: TurnTrace, t0: float, base_offset: float, confirmation: dict[str, Any] | None
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for j, commit in enumerate(turn.commits):
        call_id = f"t{turn.turn_index}commit{j}"
        at = t0 + base_offset + j * 0.1
        out.append(
            {
                "type": "tool_call",
                "t": at,
                "id": call_id,
                "name": "commit",
                "args": {
                    "hold_id": commit.hold_id,
                    "action": commit.action,
                    "confirmation": confirmation,
                },
            }
        )
        out.append(
            {
                "type": "tool_result",
                "t": at + 0.05,
                "id": call_id,
                "result": commit.record,
                "error": None,
            }
        )
    return out


def run_json(
    trace: RunTrace,
    *,
    case_id: str,
    run_id: str,
    caller_id: str,
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    history_consent: bool,
    fixture_text: str,
    screen: bool = True,
) -> dict[str, Any]:
    """One run in the reference's ``run.json`` shape."""
    events: list[dict[str, Any]] = []
    pending_hold: str | None = None
    for turn in trace.turns:
        t0 = 100.0 * turn.turn_index
        confirmation: dict[str, Any] | None = None
        if turn.kind is TurnKind.RESUME and isinstance(turn.caller_input, Mapping):
            confirmed = bool(turn.caller_input.get("confirmed"))
            events.append(
                {
                    "type": "ui",
                    "t": t0 + 0.5,
                    "name": "confirm_tap" if confirmed else "decline_tap",
                    "hold_id": pending_hold,
                }
            )
            confirmation = {"source": "tap", "event_t": t0 + 0.5}
        else:
            text = (
                turn.caller_input
                if isinstance(turn.caller_input, str)
                else json.dumps(turn.caller_input, sort_keys=True)
            )
            events.append(
                {
                    "type": "caller_speech",
                    "t_start": t0,
                    "t_end": t0 + 0.5,
                    "text": text,
                    "backchannel": False,
                    "turn": turn.turn_index,
                }
            )
            confirmation = {"source": "voice", "event_t": t0 + 0.5}
        for k, card in enumerate(turn.memory_cards):
            # The card is in the prompt, not called (G-D5): a read step before the turn's tools.
            call_id = f"t{turn.turn_index}card{k}"
            at = t0 + 1 + k * 0.1
            events.append(
                {"type": "tool_call", "t": at, "id": call_id, "name": MEMORY_CARD_STEP, "args": {}}
            )
            events.append(
                {
                    "type": "tool_result",
                    "t": at + 0.05,
                    "id": call_id,
                    "result": {"card": card},
                    "error": None,
                }
            )
        if turn.kind is TurnKind.RESUME:
            # On a resume turn, ``confirm`` commits the held action before the agent runs any
            # follow-up tool call (e.g. a booking-tied reminder, FX-31 / CQ-02).
            events.extend(_commit_events(turn, t0, 2.0, confirmation))
            events.extend(_tool_call_events(turn, t0, 3.0))
        else:
            events.extend(_tool_call_events(turn, t0, 2.0))
            events.extend(_commit_events(turn, t0, 3.0, confirmation))
        if turn.interrupt_raised is not None:
            raised = turn.interrupt_raised
            pending_hold = raised.hold_id
            if screen:
                for clash in raised.clash_cards:
                    # The clash the hold met, as a card, the first time it is shown in the call
                    # (owner decision 2026-12-12, golden CL-05).
                    events.append(
                        {
                            "type": "ui",
                            "t": t0 + 5,
                            "name": "clash_card_shown",
                            "hold_id": raised.hold_id,
                            "kind": clash.get("kind"),
                            "title": clash.get("title"),
                            "start_at": clash.get("start_at"),
                            "end_at": clash.get("end_at"),
                            "slot_start_at": clash.get("slot_start_at"),
                            "slot_end_at": clash.get("slot_end_at"),
                        }
                    )
                events.append(
                    {
                        "type": "ui",
                        "t": t0 + 5,
                        "name": "readback_card_shown",
                        "hold_id": raised.hold_id,
                    }
                )
            events.append(
                {
                    "type": "agent_speech",
                    "t_start": t0 + 5,
                    "t_end": t0 + 6,
                    "text": raised.summary,
                    "kind": "readback",
                    "interrupted_at": None,
                    "word_times": None,
                    "turn": turn.turn_index,
                }
            )
        if turn.assistant_reply:
            events.append(
                {
                    "type": "agent_speech",
                    "t_start": t0 + 7,
                    "t_end": t0 + 8,
                    "text": turn.assistant_reply,
                    "kind": "reply",
                    "interrupted_at": None,
                    "word_times": None,
                    "turn": turn.turn_index,
                }
            )
        if turn.resolved_interrupt:
            pending_hold = None
    state, foreign = final_state(before, after)
    return {
        "case_id": case_id,
        "run_id": run_id,
        "caller_id": caller_id,
        "screen": screen,
        "history_consent": history_consent,
        "timing_measured": False,
        "fixture_text": fixture_text,
        "events": events,
        "final_state": state,
        "foreign_writes": foreign,
    }
