"""A prepaid booking is paid on the caller's own device, never by the concierge (#265).

Feature ``concierge-prepaid-checkout``, FR-006/FR-007/FR-008 and INV-004. Two things live here, both
read by the graph's ``confirm`` node and by nothing else:

* :func:`known_prepaid`: is the held create a booking the concierge must never send to the hold
  confirm? Yes when the quote said money is due, or when the hold confirm itself already refused it
  as ``prepayment_required``.
* :func:`approval_request_sentence`: the fixed sentence the caller hears or reads instead of a
  booking confirmation, once the approval request is out (voice-gateway-relay-only FR-033/FR-035).
  It says the backend's own amount when one is known, and never claims a booking, a payment or that
  nothing is due. It never sends the caller off to find something on their own (FR-041): the request is sent.
* :func:`approval_facts`: what the approval request names (the hold, the service, the time, the
  venue, what is due), read from the pending confirmation and nothing else.

And, from #266, the report that ends it (FR-009..FR-013, INV-006, INV-008):

* :class:`PaymentReport` and :func:`payment_report_of`: what the app says when the card payment
  ended, reduced to four fields and validated against fixed lists. It is the value that resumes the
  gate, never a yes or a no.
* the outcome sentences. "Booked" is said by :func:`booked_sentence` and by no other path, and it
  is chosen only by :func:`paid_sentence` for an appointment read that returned Confirmed.

The sentences are fixed text built here, never the model's words, and carry no identifier.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from concierge.tools.backend import _spoken_amount
from concierge.tools.contracts import BookingStatus, Prepayment, PrepaymentStatus


def known_prepaid(pending: Mapping[str, Any]) -> bool:
    """Whether ``pending`` (a pending confirmation) is a booking that is paid in the app.

    ``prepayment.status == "due"`` is a quote that said so; ``prepayment_required`` is the hold
    confirm's own refusal, which holds even when no quote could be read. ``none`` and ``unknown``
    alone are not prepaid: an unreadable quote is not an answer, and the yes still goes to the hold
    confirm, whose refusal then decides (EC-004).
    """
    if pending.get("prepayment_required") is True:
        return True
    prepayment = pending.get("prepayment")
    return (
        isinstance(prepayment, Mapping) and prepayment.get("status") == PrepaymentStatus.DUE.value
    )


def _terms(prepayment: Prepayment | Mapping[str, Any] | None) -> str | None:
    """What is to be paid now, as the readback says it, or ``None`` when no amount is known.

    The figure and currency are the backend's own (INV-007). A partial prepayment says the rest is
    paid at the venue, a full one says it is paid in full, and a price that is not fixed claims
    neither. Anything that is not a readable ``due`` quote has no amount to say.
    """
    if prepayment is None:
        return None
    data = prepayment.model_dump() if isinstance(prepayment, Prepayment) else dict(prepayment)
    if str(data.get("status")) != PrepaymentStatus.DUE.value:
        return None
    due, currency, total = data.get("due"), data.get("currency"), data.get("total")
    if not isinstance(due, (int, float)) or isinstance(due, bool) or due <= 0 or not currency:
        return None
    amount = _spoken_amount(float(due), str(currency))
    try:
        paid = Decimal(str(due))
        whole = Decimal(str(total)) if total is not None else None
    except InvalidOperation:
        return f"{amount} to pay now"
    if whole is not None and paid < whole:
        return f"a deposit of {amount} to pay now and the rest at the venue"
    if whole is not None and paid == whole:
        return f"{amount} to pay now, paid in full"
    return f"{amount} to pay now"


def approval_request_sentence(prepayment: Prepayment | Mapping[str, Any] | None) -> str:
    """The fixed answer to a yes (or a Book tap) for a booking that is paid in the app, said with
    the approval request that goes out beside it (FR-033, FR-035).

    It says an amount only when the backend's quote gave one, and otherwise says none: never a
    figure the concierge worked out and never that nothing is due. It does not say the booking is
    made, and it does not say anything was paid, because neither happened. It never points to a
    card or a button: the app raises the approval itself (FR-036), and a second yes sends the
    request again, never a line about the screen (FR-041).
    """
    terms = _terms(prepayment)
    lead = (
        f"This booking is paid for up front: {terms}."
        if terms
        else "This booking is paid for up front."
    )
    return f"{lead} I've sent it to your phone to approve."


APPROVAL_REQUEST_KEY = "approval_request"
"""The key of an interrupt payload that says the approval request is out for the hold: the API
reads it to send the approval request card (and never the confirm card) beside the sentence."""

APPROVAL_OPEN_KEY = "approval_open"
"""Set on the interrupt payload that re-arms a hold after the app said it was not approved or not
paid: the sentence is spoken, no card is sent (the app's own card can ask again, FR-040), and the
next yes sends the approval request again."""

_CURRENCY_CODE_CHARS = 3


def _money(amount: float, currency: object) -> dict[str, Any]:
    """A catalog ``Money``: the backend's own figure, verbatim, with its ISO code when it has one."""
    money: dict[str, Any] = {"amount": amount}
    if isinstance(currency, str) and len(currency) == _CURRENCY_CODE_CHARS and currency.isupper():
        money["currency"] = currency
    return money


def approval_facts(pending: Mapping[str, Any]) -> dict[str, Any]:
    """What the approval request for ``pending`` names, as plain JSON.

    Read from the pending confirmation the hold built (never from model text): the hold, what it
    does, the service, the time (with its zone), the venue, and what is due. ``payment`` is
    ``due`` for a booking known to be paid in the app, ``none`` for a quote that asked for nothing
    (and for every action that takes no payment), and ``unknown`` for a create whose quote could
    not be read: that is never "nothing due" (EC-004), so it carries no amount. ``amount_due`` is
    the backend's own figure for ``due`` when a quote gave one, and zero for ``none``.
    """
    payment = "unknown"
    amount_due: dict[str, Any] | None = None
    prepayment = pending.get("prepayment")
    quote = prepayment if isinstance(prepayment, Mapping) else {}
    if known_prepaid(pending):
        payment = "due"
        due = quote.get("due")
        if (
            quote.get("status") == PrepaymentStatus.DUE.value
            and isinstance(due, (int, float))
            and not isinstance(due, bool)
            and due > 0
        ):
            amount_due = _money(float(due), quote.get("currency"))
    elif pending.get("action") != "create" or quote.get("status") == PrepaymentStatus.NONE.value:
        payment = "none"
        amount_due = {"amount": 0}
    facts: dict[str, Any] = {
        "hold_id": pending["hold_id"],
        "action": pending["action"],
        "payment": payment,
    }
    for key, value in (
        ("service", pending.get("service")),
        ("venue", pending.get("business_name")),
        ("start_at", pending.get("start_at")),
        ("time_zone", pending.get("time_zone")),
    ):
        if isinstance(value, str) and value.strip():
            facts[key] = value
    if amount_due is not None:
        facts["amount_due"] = amount_due
    return facts


PAYMENT_REPORT_KEY = "payment_report"
"""The one key of the value a report resumes the gate with."""

PAYMENT_OUTCOME_MARK = "payment_outcome"
"""Set on the fixed reply a report ends the turn with: the graph routes to its end on it, and the
API streams it as the turn's words (a node's message is not a model chunk)."""

PAYMENT_OUTCOMES = ("paid", "not_paid")
PAYMENT_REASONS = (
    "cancelled",
    "declined",
    "window_lapsed",
    "slot_unavailable",
    "could_not_start",
    "unknown",
)
_ID_MAX_CHARS = 128


@dataclass(frozen=True)
class PaymentReport:
    """The four things a payment report may say: which hold, what happened, why, and which booking.

    Built only by :func:`payment_report_of` from a client's context, so a field that is not one of
    these never gets this far (INV-008): no card data, no client secret, no token, no PIN.
    """

    hold_id: str
    outcome: str
    reason: str | None = None
    appointment_id: str | None = None

    def resume_value(self) -> dict[str, dict[str, str]]:
        """The value that resumes a gate: the report under its own key, empty fields left out."""
        fields = {
            "hold_id": self.hold_id,
            "outcome": self.outcome,
            "reason": self.reason,
            "appointment_id": self.appointment_id,
        }
        return {PAYMENT_REPORT_KEY: {k: v for k, v in fields.items() if v is not None}}


def _identifier(value: object) -> str | None:
    """``value`` when it is a non-empty, bounded string, else ``None``."""
    if isinstance(value, str) and value.strip() and len(value) <= _ID_MAX_CHARS:
        return value
    return None


def payment_report_from(context: Mapping[str, Any]) -> PaymentReport | None:
    """A report from a client's ``context``, keeping only its four fields, or ``None`` when any of
    them is not what the contract allows. Nothing else in ``context`` is read."""
    hold_id = _identifier(context.get("hold_id"))
    outcome = context.get("outcome")
    if hold_id is None or outcome not in PAYMENT_OUTCOMES:
        return None
    reason = context.get("reason")
    if reason is not None and reason not in PAYMENT_REASONS:
        return None
    appointment_id = context.get("appointment_id")
    if appointment_id is not None and _identifier(appointment_id) is None:
        return None
    return PaymentReport(
        hold_id=hold_id,
        outcome=str(outcome),
        reason=str(reason) if reason is not None else None,
        appointment_id=str(appointment_id) if appointment_id is not None else None,
    )


def payment_report_of(answer: object) -> PaymentReport | None:
    """The report a gate's resume value carries, or ``None`` when it is not a valid one."""
    if not isinstance(answer, Mapping):
        return None
    inner = answer.get(PAYMENT_REPORT_KEY)
    return payment_report_from(inner) if isinstance(inner, Mapping) else None


def is_payment_report_shaped(answer: object) -> bool:
    """Whether a resume value claims to be a report, valid or not: it is never read as a yes."""
    return isinstance(answer, Mapping) and PAYMENT_REPORT_KEY in answer


APPROVAL_REPORT_KEY = "approval_report"
"""The one key of the value an approval report resumes the gate with."""

APPROVAL_OUTCOMES = ("approved", "not_approved")
APPROVAL_REASONS = ("cancelled", "failed", "unknown")


@dataclass(frozen=True)
class ApprovalReport:
    """The three things an approval report may say: which hold, whether the caller approved it,
    and why not. Built only by :func:`approval_report_from`, so a field that is not one of these
    never gets this far (INV-004): no card data, no PIN, no token, no biometric result."""

    hold_id: str
    outcome: str
    reason: str | None = None

    def resume_value(self) -> dict[str, dict[str, str]]:
        """The value that resumes a gate: the report under its own key, empty fields left out."""
        fields = {"hold_id": self.hold_id, "outcome": self.outcome, "reason": self.reason}
        return {APPROVAL_REPORT_KEY: {k: v for k, v in fields.items() if v is not None}}


def approval_report_from(context: Mapping[str, Any]) -> ApprovalReport | None:
    """A report from a client's ``context``, keeping only its three fields, or ``None`` when any of
    them is not what the contract allows. Nothing else in ``context`` is read."""
    hold_id = _identifier(context.get("hold_id"))
    outcome = context.get("outcome")
    if hold_id is None or outcome not in APPROVAL_OUTCOMES:
        return None
    reason = context.get("reason")
    if reason is not None and reason not in APPROVAL_REASONS:
        return None
    return ApprovalReport(
        hold_id=hold_id, outcome=str(outcome), reason=str(reason) if reason is not None else None
    )


def approval_report_of(answer: object) -> ApprovalReport | None:
    """The report a gate's resume value carries, or ``None`` when it is not a valid one."""
    if not isinstance(answer, Mapping):
        return None
    inner = answer.get(APPROVAL_REPORT_KEY)
    return approval_report_from(inner) if isinstance(inner, Mapping) else None


def is_approval_report_shaped(answer: object) -> bool:
    """Whether a resume value claims to be an approval report, valid or not: never read as a yes."""
    return isinstance(answer, Mapping) and APPROVAL_REPORT_KEY in answer


_UNPAYABLE_REASONS = ("window_lapsed", "slot_unavailable")
"""Payment reasons after which the hold cannot be approved again: its time to pay ran out or its
slot was taken. Every other reason leaves it approvable while it lives (EC-005)."""


def keeps_hold_open(report: PaymentReport | ApprovalReport) -> bool:
    """Whether the hold stays open and approvable after ``report``.

    A not-approved report always does (FR-040), and so does a payment that did not go through for
    a reason the caller can try again after, such as a decline (EC-005). A report that the time
    to pay ran out or the slot was taken does not: that hold is over. A paid report never does:
    the booking is made from it and the hold is released.
    """
    if isinstance(report, ApprovalReport):
        return report.outcome == "not_approved"
    return report.outcome == "not_paid" and report.reason not in _UNPAYABLE_REASONS


_NOT_PAID = "did not go through and nothing was booked."
_REASON_LEADS = {
    "cancelled": "You cancelled the payment, so it",
    "declined": "Your card was declined, so the payment",
    "window_lapsed": "The time to pay ran out, so the payment",
    "slot_unavailable": "That time was taken before the payment could finish, so it",
}


def booked_sentence() -> str:
    """The only sentence that says a booking exists. Said for an appointment read as Confirmed."""
    return "Your payment went through and you're booked. You will find it in your appointments."


def payment_pending_sentence() -> str:
    """The payment was taken but the booking still reads payment pending (FR-010)."""
    return "Your payment is being confirmed and will show in your appointments shortly."


_NEXT_STEP = {
    "window_lapsed": "Say so and I'll hold it again.",
    "slot_unavailable": "Say so and I'll look for another time.",
}
"""What a payment that ended the hold offers next. Without it the turn ended on a closed line and
the caller had to know to ask again (#274). Only those two reasons end the hold, so only they have
one: every other reason leaves the hold open and is told to say yes (:data:`_TRY_AGAIN`)."""


def not_paid_sentence(reason: str | None) -> str:
    """The payment did not go through, so nothing was booked (FR-011). The reason picks the
    wording and nothing else: no amount, no card detail. A payment that ended the hold offers the
    next step: to hold it again, or to look for another time."""
    lead = _REASON_LEADS.get(reason or "", "The payment")
    sentence = f"{lead} {_NOT_PAID}"
    next_step = _NEXT_STEP.get(reason or "")
    return f"{sentence} {next_step}" if next_step else sentence


def hold_lapsed_sentence() -> str:
    """The answer to a yes that came after the hold's time ran out (#274): nothing is approved
    for a hold that is over, and the caller is offered a new one."""
    return "The hold on that time ran out, so nothing was booked. Say so and I'll hold it again."


_APPROVAL_LEADS = {
    "cancelled": "You cancelled the approval, so",
    "failed": "The approval did not go through, so",
}
_TRY_AGAIN = "Say yes to approve it again while it is held."


def not_approved_sentence(reason: str | None) -> str:
    """The approval did not happen, so nothing was booked, and the hold can be approved again."""
    lead = _APPROVAL_LEADS.get(reason or "", "The approval did not go through, so")
    return f"{lead} nothing was booked. {_TRY_AGAIN}"


def not_paid_retry_sentence(reason: str | None) -> str:
    """:func:`not_paid_sentence` for a payment after which the hold stays open (EC-005): nothing
    was booked, and a yes approves it again."""
    return f"{not_paid_sentence(reason)} {_TRY_AGAIN}"


def paid_sentence(status: BookingStatus | None) -> str:
    """What a paid report is answered with, from the appointment read (INV-006).

    Confirmed is booked. Payment pending is a payment being confirmed. Anything else, and no
    appointment at all (not found, another client's, unreadable), is a payment that did not go
    through, because nothing the backend shows says otherwise.
    """
    if status is BookingStatus.CONFIRMED:
        return booked_sentence()
    if status is BookingStatus.PAYMENT_PENDING:
        return payment_pending_sentence()
    return not_paid_sentence(None)


def stale_approval_sentence() -> str:
    """The answer to an approval report that does not belong to an open request: nothing is changed
    and nothing is said about a booking."""
    return (
        "That approval is no longer open, so nothing has changed from here. "
        "Your appointments show where it stands."
    )


def stale_report_sentence() -> str:
    """The answer to a report that does not belong to an open payment card: nothing is changed and
    nothing is said about a booking."""
    return (
        "That payment card is no longer open, so nothing has changed from here. "
        "Your appointments show where it stands."
    )
