"""Backend refusal codes -> the outcome class and the sentence the model reads (FR-028..031, FR-051).

One table, shared by the stub and the HTTP client, so a refusal reads the same whichever backend
raised it. The backend's own detail text is never forwarded (INV-007); each sentence is fixed here,
written as a recovery instruction (ADR-0008), and carries no identifier (INV-003).

Sentences are action-neutral where one code can arrive on several actions: the caller of
``refusal`` appends the per-action outcome line ("nothing was booked") where it knows the action.
A code that can only arrive while proposing says that nothing was proposed or changed.

The table covers every code the backend's contract defines. An unlisted code degrades to the
generic sentence (FR-029), with the code preserved on the exception.
"""

from __future__ import annotations

from collections.abc import Iterable

from concierge.tools.backend import (
    BackendError,
    CommitOutcomeUnknown,
    HoldExpired,
    PrepaymentRequired,
    SlotTaken,
)

_GENERIC = "the booking system refused; nothing changed"


def staff_name_miss(staff_name: str, roster: Iterable[str]) -> BackendError:
    """Report the eligible names and how to recover a spoken near-match."""
    return BackendError(
        f"nobody called {staff_name!r} does that service there. "
        f"It can be done by: {', '.join(roster)}. "
        "If the spoken name has a single close match from their booking history on this roster, "
        "retry availability with that exact roster name and say it in the confirmation. "
        "Ask which person they mean if the match is unclear."
    )


# FR-030: the proposal routes are not served at all (a 404 that carries no refusal code).
ROUTE_NOT_AVAILABLE_CODE = "route_not_available"
ROUTE_NOT_AVAILABLE = "booking changes aren't available yet; nothing was booked or changed"

# Codes that mean OUR request was wrong, not the caller's situation. They are logged at error by
# the HTTP client (without the backend's text) and the model is told only that nothing happened.
BUG_CLASS_CODES = frozenset(
    {"invalid_hold_request", "idempotency_key_required", "idempotency_key_reused"}
)

_NOT_ONLINE_AT_THAT_TIME = (
    "that time can't be booked online; offer a time that get_availability lists; "
    "nothing was proposed"
)
_NOT_TAKING_ONLINE_BOOKINGS = (
    "that business isn't taking online bookings for that; offer something else it does take "
    "online; nothing was proposed"
)
_PICK_A_FUTURE_DAY_AND_WINDOW = (
    "a waitlist request needs a future day and a start and end time within that day; ask for "
    "them; nothing was added"
)
_LAPSED = "the proposal lapsed; offer to propose it again"
_OUTCOME_UNKNOWN = (
    "the booking system did not confirm whether this went through, so the outcome is "
    "unknown; call my_bookings and read the caller's bookings before saying anything about "
    "whether it happened"
)
# FR-021/FR-024: a commit that never got a usable answer, as opposed to one the backend answered
# "already committed". Same sentence, its own code so the two stay tellable apart in a log.
COMMIT_OUTCOME_UNKNOWN_CODE = "commit_outcome_unknown"
_BUG = "something went wrong on our side; nothing was booked or changed"
#: The words a slot-taken refusal always carries: the brain's own options line reads them to say
#: why the time asked for is gone (``caller_pick.options_instead``).
SLOT_TAKEN_PHRASE = "taken moments ago"

REFUSALS: dict[str, tuple[type[BackendError], str]] = {
    # Proposing a time
    "slot_unavailable": (
        SlotTaken,
        "that time isn't free; call get_availability for the same business, service and day "
        "and offer the times it lists",
    ),
    "start_in_past": (BackendError, _NOT_ONLINE_AT_THAT_TIME),
    "too_soon": (BackendError, _NOT_ONLINE_AT_THAT_TIME),
    "beyond_booking_window": (BackendError, _NOT_ONLINE_AT_THAT_TIME),
    "off_grid": (BackendError, _NOT_ONLINE_AT_THAT_TIME),
    # The business is not taking online bookings for that
    "business_not_bookable": (BackendError, _NOT_TAKING_ONLINE_BOOKINGS),
    "location_not_bookable": (BackendError, _NOT_TAKING_ONLINE_BOOKINGS),
    "service_not_bookable": (BackendError, _NOT_TAKING_ONLINE_BOOKINGS),
    "staff_not_bookable": (BackendError, _NOT_TAKING_ONLINE_BOOKINGS),
    "staff_not_offering_service": (BackendError, _NOT_TAKING_ONLINE_BOOKINGS),
    "location_mismatch": (BackendError, _NOT_TAKING_ONLINE_BOOKINGS),
    # Cancel and reschedule
    "booking_not_found": (
        BackendError,
        "that is not one of their bookings; list their bookings and ask which one they mean",
    ),
    "booking_not_cancellable": (
        BackendError,
        "that booking can't be changed online in its current state; nothing changed",
    ),
    "inside_cancellation_window": (
        BackendError,
        "it is too close to the time to change online; nothing changed",
    ),
    # Waitlist (propose and commit)
    "date_in_past": (BackendError, _PICK_A_FUTURE_DAY_AND_WINDOW),
    "invalid_timeslot": (BackendError, _PICK_A_FUTURE_DAY_AND_WINDOW),
    "waitlist_disabled": (
        BackendError,
        "this location doesn't keep a waitlist; offer times that are free instead; "
        "nothing was added",
    ),
    "waitlist_window_too_soon": (
        BackendError,
        "that is too soon for the waitlist; offer a later day or a time get_availability "
        "lists; nothing was added",
    ),
    "already_waiting": (
        BackendError,
        "they are already on that waitlist; nothing was added; tell them they will get a "
        "notification if a spot opens",
    ),
    # Holds
    "hold_limit_reached": (
        BackendError,
        "too many changes are waiting for confirmation; ask them to finish or drop one first; "
        "nothing was proposed",
    ),
    "invalid_hold_request": (BackendError, _BUG),
    "slot_taken": (
        SlotTaken,
        f"that time was {SLOT_TAKEN_PHRASE} by someone else and is no longer free; tell the caller "
        "plainly that it was just taken, never that it is free again or was a clash; call "
        "get_availability for the same business, service and day and offer the two nearest times "
        "it lists (with the taken one, three times in the reply); don't propose again until they "
        "pick one",
    ),
    "hold_stale": (
        BackendError,
        "the booking's details changed since the proposal; propose it again so they hear the "
        "current terms; nothing changed",
    ),
    # Arrives on a propose and, when another booking landed since, on the confirm.
    "client_time_conflict": (
        BackendError,
        "that time overlaps another booking the caller already has; call my_bookings to see "
        "which, then offer a different time",
    ),
    # A late fee the proposal did not mention (a reschedule or cancel confirmed inside the
    # window). The fee is never read back here, so proposing again would have them agree to a fee
    # they never heard: the app, which shows it, is where it can be accepted.
    "cancellation_fee_required": (
        BackendError,
        "changing that booking now carries a late fee, which can't be agreed here; they can "
        "make the change in the app, where the fee is shown; nothing changed",
    ),
    "hold_expired": (HoldExpired, _LAPSED),
    "hold_released": (HoldExpired, _LAPSED),
    "hold_not_found": (HoldExpired, _LAPSED),
    "hold_already_committed": (CommitOutcomeUnknown, _OUTCOME_UNKNOWN),
    "idempotency_key_required": (BackendError, _BUG),
    "idempotency_key_reused": (BackendError, _BUG),
    # The booking is paid for in the app: nothing was committed and the hold is still open. The
    # graph answers the caller itself (fixed text); this sentence is only what a tool would read.
    "prepayment_required": (
        PrepaymentRequired,
        "this booking is paid for up front on the caller's own device, so it was not booked; "
        "the proposal is still open for them to pay from, so don't propose it again",
    ),
    # Any route (FR-031)
    "profile_incomplete": (
        BackendError,
        "their profile is incomplete; ask them to finish their profile in the app first; "
        "nothing was booked",
    ),
}


def refusal(code: str) -> BackendError:
    """The exception for a backend refusal ``code``: the mapped class and fixed sentence.

    An unknown code is a plain ``BackendError`` with the generic sentence; the code is kept on
    ``exc.code`` either way.
    """
    outcome, sentence = REFUSALS.get(code, (BackendError, _GENERIC))
    return outcome(sentence, code=code)


def commit_outcome_unknown() -> CommitOutcomeUnknown:
    """A commit whose answer never came (or could not be read): it may have landed (FR-021)."""
    return CommitOutcomeUnknown(_OUTCOME_UNKNOWN, code=COMMIT_OUTCOME_UNKNOWN_CODE)


def route_not_available() -> BackendError:
    """FR-030: the hold routes answered not-found with no refusal code, so they are not deployed."""
    return BackendError(ROUTE_NOT_AVAILABLE, code=ROUTE_NOT_AVAILABLE_CODE)
