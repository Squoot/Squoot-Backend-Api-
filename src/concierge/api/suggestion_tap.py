"""A tapped concierge suggestion as a live turn (concierge-agent-parity FR-030, FR-031, T2.9).

The app sends the first ``/v1/chat`` turn after a push tap with the push's ``suggestion_id``. This
module turns that id into what the turn needs, or into nothing:

1. The id is looked up only if it has the shape of one; the suggestion is used only when its owner
   is the verified caller (INV-002, INV-003). Anything else is ignored, logged by a reason word and
   never by an id or an owner: the turn runs as if no id had come.
2. An expired suggestion, or one whose slot a live availability read no longer lists, becomes a
   context block that says it is gone and never offers its time (FR-031).
3. A live one becomes a context block that restates it, plus the turn's words: a Hold tap on that
   exact slot, written the way the app's own time-card tap is (``agent_ui.actions.action_words``).
   That makes the tap the caller's pick of the service and the time, which the gate's caller-pick
   check reads (FR-031/FR-032 of `voice-gateway-relay-only`), and nothing more: the model may only
   propose a ``hold_*``, and only ``confirm`` commits, on the caller's explicit yes (INV-001).
4. A live suggestion that moves a booking (``option.reschedule_of``, decision D10) is checked
   first against the caller's own upcoming bookings (``capabilities._owned_booking``, the scoping a
   ``hold_reschedule_booking`` uses): a booking that is not theirs, gone, or no longer later than
   the slot makes it gone (``BOOKING_GONE``). Otherwise the block asks for
   ``hold_reschedule_booking`` on that booking, and the turn's words are the same Hold tap with the
   booking's handle in what it carried. The app has no reschedule card action, so the tap is the
   caller's pick of the new time exactly as a time-card Hold tap is. A booking (or slot) that
   cannot be checked gives a reschedule-specific "could not be checked" block: no move and no
   new booking from it, and no tap words, so nothing in the turn is the caller's pick.

Identifiers in either block are this conversation's handles (``tools/handles.py``), never the raw
ids the suggestion stores: the model sees what a tool result would have shown it.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any

from concierge.agent_ui.actions import CardAction, action_words
from concierge.agent_ui.cards import HOLD_SLOT_ACTION_NAME
from concierge.suggestions import Suggestion, SuggestionStore, is_suggestion_id
from concierge.tools import capabilities
from concierge.tools.backend import BackendError
from concierge.tools.handles import HandleStore, get_handle_store
from concierge.tools.principal import Principal

logger = logging.getLogger(__name__)

RECHECK_TIMEOUT_SECONDS = 4.0
"""How long the live slot re-check may take. One that does not answer in time is "could not be
checked", never "free"."""

_RECHECK_WINDOW = timedelta(hours=1)


class TapOutcome(StrEnum):
    LIVE = "live"
    EXPIRED = "expired"
    TAKEN = "taken"
    UNCHECKED = "unchecked"
    BOOKING_GONE = "booking_gone"  # D10: the booking it would move is not the caller's, or gone


@dataclass(frozen=True)
class TapTurn:
    """What a tap gives its turn: the context block, and on a live tap the turn's words and the
    re-checked facts the reply verifier may lean on (T2.15)."""

    outcome: TapOutcome
    context: str
    turn_text: str | None = None
    evidence: tuple[str, ...] = ()


async def resolve_tap(
    store: SuggestionStore,
    backend: Any,
    principal: Principal,
    suggestion_id: str,
    *,
    thread_id: str,
    now: datetime,
    handles: HandleStore | None = None,
    conversation_id: str | None = None,
) -> TapTurn | None:
    """The tap's turn, or ``None`` when the suggestion is ignored. Never raises.

    ``conversation_id`` (the session the tap opened, never the thread id, which names the user)
    is logged beside the suggestion id once the suggestion is the caller's, so the tap is
    attributable to it (FR-034)."""
    if not is_suggestion_id(suggestion_id):
        logger.info("suggestion tap ignored: malformed")
        return None
    try:
        suggestion = await store.get(suggestion_id)
    except Exception:  # noqa: BLE001 — a store that cannot answer costs the context, not the turn
        logger.warning("suggestion tap ignored: store unavailable")
        return None
    if suggestion is None:
        logger.info("suggestion tap ignored: unknown")
        return None
    if suggestion.owner_user_id != principal.user_id:
        logger.warning("suggestion tap ignored: not the caller's")
        return None
    store_of_handles = handles or get_handle_store()
    try:
        ids = await store_of_handles.substitute(
            thread_id,
            {
                "business_id": suggestion.option.business_id,
                "location_id": suggestion.option.location_id,
                "staff_id": suggestion.option.staff_id,
            },
        )
    except Exception:  # noqa: BLE001 — no handles, no block: a raw id must never reach the model
        logger.warning("suggestion tap ignored: handles unavailable")
        return None
    if suggestion.expired(now):
        outcome = TapOutcome.EXPIRED
    else:
        outcome = await _recheck(backend, principal, suggestion)
    if outcome is TapOutcome.LIVE and suggestion.option.reschedule_of:
        outcome = await _check_moved_booking(backend, principal, suggestion)
        if outcome is TapOutcome.LIVE:
            try:
                ids |= await store_of_handles.substitute(
                    thread_id, {"booking_ref": suggestion.option.reschedule_of}
                )
            except Exception:  # noqa: BLE001 — as above: no handle, no block
                logger.warning("suggestion tap ignored: handles unavailable")
                return None
    logger.info(
        "suggestion tap: %s (suggestion=%s conversation=%s)",
        outcome.value,
        suggestion.suggestion_id,
        conversation_id or "-",
    )
    if outcome is TapOutcome.LIVE:
        return TapTurn(
            outcome,
            _live_context(suggestion, ids),
            _hold_tap_words(suggestion, ids),
            (_trusted_facts(suggestion),),
        )
    return TapTurn(outcome, _gone_context(suggestion, ids, outcome))


async def _recheck(backend: Any, principal: Principal, suggestion: Suggestion) -> TapOutcome:
    """Whether the suggestion's slot is still free, read live through the availability capability
    the model's own ``get_availability`` uses (FR-031)."""
    option = suggestion.option
    try:
        slots = await asyncio.wait_for(
            capabilities.get_availability(
                principal,
                backend,
                option.business_id,
                option.service,
                option.start_at,
                option.start_at + _RECHECK_WINDOW,
                option.staff_name,
                location_id=option.location_id,
            ),
            timeout=RECHECK_TIMEOUT_SECONDS,
        )
    except Exception:  # noqa: BLE001 — an unanswered re-check is "unknown", never "free"
        logger.info("suggestion tap: slot re-check failed")
        return TapOutcome.UNCHECKED
    for slot in slots:
        if slot.start_at == option.start_at and (
            option.staff_id is None or slot.staff_id == option.staff_id
        ):
            return TapOutcome.LIVE
    return TapOutcome.TAKEN


async def _check_moved_booking(
    backend: Any, principal: Principal, suggestion: Suggestion
) -> TapOutcome:
    """D10: whether the booking a reschedule suggestion moves is still the caller's own, still to
    come and still later than the suggested time. Read through the ownership check a
    ``hold_reschedule_booking`` makes, so the tap can never hand the model a booking that is not
    theirs: the suggestion's owner was checked, and so is the booking now."""
    option = suggestion.option
    assert option.reschedule_of is not None
    try:
        existing = await asyncio.wait_for(
            capabilities._owned_booking(principal, backend, option.reschedule_of),
            timeout=RECHECK_TIMEOUT_SECONDS,
        )
    except BackendError:
        logger.info("suggestion tap: the booking to move is not the caller's upcoming one")
        return TapOutcome.BOOKING_GONE
    except Exception:  # noqa: BLE001 — an unanswered read is "unknown", never "theirs"
        logger.info("suggestion tap: booking re-check failed")
        return TapOutcome.UNCHECKED
    if existing.start_at <= option.start_at:
        return TapOutcome.BOOKING_GONE
    return TapOutcome.LIVE


def _trusted_facts(suggestion: Suggestion) -> str:
    """A live suggestion's time and price as trusted evidence for the reply verifier (T2.15): the
    time was re-checked just now and the price is the one its run read from a tool. Shaped like a
    tool result, so the verifier reads it the same way. Only a live tap carries it: a gone or
    unchecked slot's time must not be confirmed by it."""
    option = suggestion.option
    facts: dict[str, object] = {"start_at": option.start_at.isoformat()}
    if option.price is not None:
        facts["price"] = float(option.price)
        if option.currency:
            facts["currency"] = option.currency
    return json.dumps(facts)


def _when(suggestion: Suggestion) -> str:
    start = suggestion.option.start_at
    return f"{start:%A %d %B %Y, %H:%M} (start_at {start.isoformat()})"


def _what(suggestion: Suggestion) -> str:
    option = suggestion.option
    staff = f", with {option.staff_name}" if option.staff_name else ""
    return f"{option.service} at {option.business_name}{staff}"


def _handles_line(suggestion: Suggestion, ids: dict[str, Any]) -> str:
    option = suggestion.option
    parts = [
        f"business_id={ids['business_id']}",
        f"location_id={ids['location_id']}",
        f"service={option.service!r}",
    ]
    if option.staff_name:
        parts.append(f"staff_name={option.staff_name!r}")
    return ", ".join(parts)


def _live_context(suggestion: Suggestion, ids: dict[str, Any]) -> str:
    option = suggestion.option
    lines = [
        "A suggestion the caller tapped (from the app, not the caller's words; its time was "
        "re-checked just now and is still free):",
        f"- {_what(suggestion)}.",
        f"- When: {_when(suggestion)}.",
    ]
    if option.price is not None:
        lines.append(f"- Price: {option.price} {option.currency or ''}".rstrip() + ".")
    staff = f", staff_id={ids['staff_id']}" if ids.get("staff_id") else ""
    if option.reschedule_of:
        # D10: it moves a booking they already have, earlier; it is never a second booking.
        lines += [
            f"- The message they were sent: {suggestion.message!r}",
            "- It moves a booking they already have there to this earlier time; it is not a new "
            "booking.",
            f"- For the hold: booking_ref={ids['booking_ref']}, "
            f"new_start_at={option.start_at.isoformat()}",
            "Restate it in one sentence and ask for a yes, by proposing it with "
            "hold_reschedule_booking and exactly these values: its confirmation asks the caller, "
            "and only their yes moves it. Never propose hold_create_booking from this "
            "suggestion, and propose nothing else from it.",
        ]
        return "\n".join(lines)
    lines += [
        f"- The message they were sent: {suggestion.message!r}",
        f"- For the hold: {_handles_line(suggestion, ids)}{staff}, "
        f"start_at={option.start_at.isoformat()}",
        "Restate it in one sentence and ask for a yes, by proposing it with hold_create_booking "
        "and exactly these values: its confirmation asks the caller, and only their yes books "
        "it. Propose nothing else from this suggestion.",
    ]
    return "\n".join(lines)


def _gone_context(suggestion: Suggestion, ids: dict[str, Any], outcome: TapOutcome) -> str:
    if outcome is TapOutcome.UNCHECKED and suggestion.option.reschedule_of:
        # D10: it would have moved a booking that could not be checked. Neither the move nor a
        # new booking is offered from it; the caller says what they want, or a fresh read does.
        return "\n".join(
            [
                "A suggestion the caller tapped (from the app, not the caller's words) would have "
                "moved one of their bookings earlier, but it could not be checked just now:",
                f"- It was: moving their booking to {_what(suggestion)}, {_when(suggestion)}.",
                f"- For a fresh availability read: {_handles_line(suggestion, ids)}.",
                "The booking could not be checked: do not propose moving it, and do not book a "
                "new one from this suggestion. Ask the caller what they would like, or check "
                "their bookings with my_bookings first and offer the move only if that booking "
                "is still theirs, still later, and get_availability lists the time.",
            ]
        )
    if outcome is TapOutcome.UNCHECKED:
        return "\n".join(
            [
                "A suggestion the caller tapped (from the app, not the caller's words) could not "
                "be re-checked just now:",
                f"- It was: {_what(suggestion)}, {_when(suggestion)}.",
                f"- For a fresh availability read: {_handles_line(suggestion, ids)}.",
                "Do not propose it as free. Read get_availability for that day first; offer it "
                "only if that result lists it, and otherwise say plainly it has gone and offer "
                "what is free now.",
            ]
        )
    why = {
        TapOutcome.EXPIRED: "it has expired",
        TapOutcome.BOOKING_GONE: "the booking it would have moved is no longer one of theirs "
        "still to come, or is no longer later than that time",
    }.get(outcome, "that time is no longer free")
    return "\n".join(
        [
            "A suggestion the caller tapped (from the app, not the caller's words) is no longer "
            f"available: {why}.",
            f"- It was: {_what(suggestion)}, {_when(suggestion)}.",
            f"- For a fresh availability read: {_handles_line(suggestion, ids)}.",
            "That suggestion is no longer available; say so plainly and offer what is free now, "
            "from a fresh get_availability (or find_openings) result only. Never propose or hold "
            "the stale time.",
        ]
    )


def _hold_tap_words(suggestion: Suggestion, ids: dict[str, Any]) -> str:
    """The live tap as the caller's turn: a Hold tap on the suggested slot, in the fixed sentence
    the app's own time-card tap becomes (``action_words``)."""
    option = suggestion.option
    staff = ids.get("staff_id") or ""
    context: dict[str, Any] = {
        "slotId": f"{staff}@{option.start_at.isoformat()}",
        "venue": option.business_name,
        "business_id": ids["business_id"],
        "location_id": ids["location_id"],
        "service": option.service,
    }
    if staff:
        context["staff_id"] = staff
    if ids.get("booking_ref"):
        # D10: the Hold moves this booking of theirs (no reschedule card action exists).
        context["booking_ref"] = ids["booking_ref"]
    return action_words(
        CardAction(
            name=HOLD_SLOT_ACTION_NAME,
            surface_id=f"suggestion-{suggestion.suggestion_id}",
            source_component_id="root",
            context=context,
        )
    )
