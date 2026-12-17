"""Taps on cards: A2UI renderer-to-agent messages, read and classified (FR-005, FR-020–FR-023).

A tap reaches the brain in one of three shapes, decided here and nowhere else:

- **The Book tap** (:func:`confirm_answer`): the one action that answers a gate (FR-020, D1.8).
  Every check must hold: name ``confirm``, the armed hold's confirm surface, its ConfirmBooking
  component, ``context.hold_id`` = that hold, ``context.confirmed`` a bool.
- **A stale Book tap** (:func:`stale_confirm_hold`): ``confirm`` on the confirm card of a hold that
  is not armed. It resumes nothing; the card comes down (FR-021).
- **An ordinary action** (:func:`action_words`): anything else, a ``confirm`` that fails any check
  included. It becomes the caller's turn in words, and with a gate armed the API marks those words
  so the gate reads them as neither a yes nor a no (FR-022, INV-001).

Nothing here logs a context value: a context is the client's and can hold anything (INV-004).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from concierge.agent_ui import (
    APPROVAL_COMPONENT_ID,
    APPROVAL_REPORT_ACTION_NAME,
    CONFIRM_ACTION_NAME,
    CONFIRM_COMPONENT_ID,
    PAYMENT_REPORT_ACTION_NAME,
    approval_surface_id,
    confirm_surface_id,
    hold_of_confirm_surface,
)
from concierge.tools.prepaid import (
    ApprovalReport,
    PaymentReport,
    approval_report_from,
    payment_report_from,
)

__all__ = [
    "ACTION_WORDS_MAX_CHARS",
    "TAP_WORDS_PREFIX",
    "CardAction",
    "MalformedAction",
    "RendererError",
    "action_words",
    "approval_report_for",
    "confirm_answer",
    "is_approval_report_action",
    "is_payment_report_action",
    "parse_action_words",
    "payment_report_for",
    "payment_report_message",
    "read_renderer_message",
    "reduced_approval_report",
    "reduced_payment_report",
    "stale_confirm_hold",
]

ACTION_WORDS_MAX_CHARS = 2000
"""The longest turn an ordinary action becomes: a card's context is small, a client's may not be."""

TAP_WORDS_PREFIX = '[The caller tapped "'
"""How the fixed sentence of :func:`action_words` begins. A turn that starts with it is a tap, not
something the caller said (:func:`parse_action_words`)."""

_TAP_WORDS = re.compile(
    r'\A\[The caller tapped "(?P<name>.*?)" on a card in the app\. '
    r"What it carried: (?P<context>.*)\]\Z",
    re.DOTALL,
)


class MalformedAction(ValueError):
    """The message is not an A2UI ``action`` or ``error`` this service can read (FR-023)."""


@dataclass(frozen=True)
class CardAction:
    """One A2UI ``action`` (``renderer_to_agent.json``)."""

    name: str
    surface_id: str
    source_component_id: str
    context: dict[str, Any] = field(default_factory=dict)
    user_message: str | None = None


@dataclass(frozen=True)
class RendererError:
    """One A2UI ``error``: the app could not draw a card. Logged, never answered (FR-005)."""

    code: str
    surface_id: str | None


def read_renderer_message(raw: object) -> CardAction | RendererError:
    """Read an ``a2ui_action`` as the client sent it, or raise :class:`MalformedAction`.

    Takes the whole renderer-to-agent message (``{"version": "1.0", "action": {...}}``) or the bare
    action object (A4). ``timestamp`` is required by A2UI but not checked: nothing here depends on
    when the tap happened.
    """
    if not isinstance(raw, dict):
        raise MalformedAction("a2ui_action must be an object")
    if "error" in raw and "action" not in raw:
        error = raw["error"]
        if not isinstance(error, dict):
            raise MalformedAction("error must be an object")
        code = error.get("code")
        surface = error.get("surfaceId")
        return RendererError(
            code=code if isinstance(code, str) else "UNKNOWN",
            surface_id=surface if isinstance(surface, str) else None,
        )
    action = raw.get("action", raw)
    if not isinstance(action, dict):
        raise MalformedAction("action must be an object")
    name = action.get("name")
    surface_id = action.get("surfaceId")
    source = action.get("sourceComponentId")
    context = action.get("context")
    for label, value in (("name", name), ("surfaceId", surface_id), ("sourceComponentId", source)):
        if not isinstance(value, str) or not value.strip():
            raise MalformedAction(f"action needs a {label}")
    if not isinstance(context, dict):
        raise MalformedAction("action needs a context object")
    user_message = action.get("userMessage")
    assert isinstance(name, str) and isinstance(surface_id, str) and isinstance(source, str)
    return CardAction(
        name=name,
        surface_id=surface_id,
        source_component_id=source,
        context=dict(context),
        user_message=user_message.strip()
        if isinstance(user_message, str) and user_message.strip()
        else None,
    )


def confirm_answer(action: CardAction, armed_hold: str | None) -> bool | None:
    """The gate answer the Book tap gives (``True`` yes, ``False`` no), or ``None`` when
    ``action`` is not the Book tap on ``armed_hold``'s confirm card (FR-020).

    Every check is needed: a Button named ``confirm`` elsewhere (iOS TC-021), the right surface
    with the wrong component, or a context naming another hold all fall through to ``None``.
    """
    if armed_hold is None or action.name != CONFIRM_ACTION_NAME:
        return None
    if action.surface_id != confirm_surface_id(armed_hold):
        return None
    if action.source_component_id != CONFIRM_COMPONENT_ID:
        return None
    if action.context.get("hold_id") != armed_hold:
        return None
    confirmed = action.context.get("confirmed")
    return confirmed if isinstance(confirmed, bool) else None


def stale_confirm_hold(action: CardAction, armed_hold: str | None) -> str | None:
    """The hold of a confirm card tapped after its gate was answered, replaced or released: a
    ``confirm`` on the confirm surface of a hold that is not ``armed_hold`` (FR-021). ``None`` for
    every other action."""
    if action.name != CONFIRM_ACTION_NAME:
        return None
    hold_id = hold_of_confirm_surface(action.surface_id)
    if hold_id is None or hold_id == armed_hold:
        return None
    return hold_id


def is_payment_report_action(action: CardAction) -> bool:
    """Whether ``action`` is a payment report by its name alone (concierge-prepaid-checkout A8).

    The name decides what the tap is, never what it carries: a report with a bad context is still
    a report, so it is never read as the caller's words (and never reaches the model, INV-008).
    """
    return action.name == PAYMENT_REPORT_ACTION_NAME


def payment_report_for(action: CardAction) -> PaymentReport | None:
    """The valid report ``action`` is, or ``None`` when it is not a report or a malformed one.

    Same checks as :func:`confirm_answer`: a card's own surface for the hold named in the context,
    that card's root component, and a context of exactly the contract's four fields. The card is
    the approval request that brought the payment card into the chat (FR-035), or the confirm card
    of a hold that was confirmed before the approval request existed. Only the four fields are
    read; every other key a client sent stops here.
    """
    if not is_payment_report_action(action):
        return None
    report = payment_report_from(action.context)
    if report is None:
        return None
    reporting_surfaces = (
        (confirm_surface_id(report.hold_id), CONFIRM_COMPONENT_ID),
        (approval_surface_id(report.hold_id), APPROVAL_COMPONENT_ID),
    )
    if (action.surface_id, action.source_component_id) not in reporting_surfaces:
        return None
    return report


def is_approval_report_action(action: CardAction) -> bool:
    """Whether ``action`` is an approval report by its name alone: like a payment report, never read
    as the caller's words, whatever it carries."""
    return action.name == APPROVAL_REPORT_ACTION_NAME


def approval_report_for(action: CardAction) -> ApprovalReport | None:
    """The valid approval report ``action`` is, or ``None`` when it is not one or is malformed.

    It must come from the approval request's own surface for the hold the context names, and from
    its root component; the context is read for exactly the contract's three fields (hold, outcome,
    reason), and anything else a client sent stops here (INV-004).
    """
    if not is_approval_report_action(action):
        return None
    if action.source_component_id != APPROVAL_COMPONENT_ID:
        return None
    report = approval_report_from(action.context)
    if report is None or action.surface_id != approval_surface_id(report.hold_id):
        return None
    return report


def reduced_approval_report(action: CardAction) -> dict[str, Any]:
    """What may be recorded or logged of an approval report: its name and, when valid, its three
    fields."""
    report = approval_report_for(action)
    if report is None:
        return {"name": APPROVAL_REPORT_ACTION_NAME}
    return {"name": APPROVAL_REPORT_ACTION_NAME, **report.resume_value()["approval_report"]}


def payment_report_message(action: CardAction) -> dict[str, Any] | None:
    """A valid report as the renderer-to-agent message the brain is sent: the contract's four
    fields and nothing else, so a stage that relays the tap never carries more than the brain
    keeps (INV-008). ``None`` for a tap that is not a valid report."""
    report = payment_report_for(action)
    if report is None:
        return None
    return {
        "version": "1.0",
        "action": {
            "name": PAYMENT_REPORT_ACTION_NAME,
            "surfaceId": action.surface_id,
            "sourceComponentId": action.source_component_id,
            "timestamp": "1970-01-01T00:00:00Z",
            "context": report.resume_value()["payment_report"],
        },
    }


def reduced_payment_report(action: CardAction) -> dict[str, Any]:
    """What may be recorded or logged of a report tap: its name and, when it is valid, the four
    fields. A malformed one is recorded as its name alone."""
    report = payment_report_for(action)
    if report is None:
        return {"name": PAYMENT_REPORT_ACTION_NAME}
    return {"name": PAYMENT_REPORT_ACTION_NAME, **report.resume_value()["payment_report"]}


def action_words(action: CardAction) -> str:
    """An ordinary action as the caller's turn in words (FR-022).

    The action's ``userMessage`` when it has one (the words the card put on the tap), otherwise a
    fixed sentence naming the action and its context, which carries what the card bound to it (a
    picked time's id, a venue). Bounded at :data:`ACTION_WORDS_MAX_CHARS`.
    """
    if is_approval_report_action(action):
        return f'[The caller\'s approval sent a "{action.name}" report.]'
    if is_payment_report_action(action):
        # Never reached for a turn that runs (the API answers a report itself), but a report's
        # context is a client's: it is not put into words, whatever it carries.
        return f'[The caller\'s card payment sent a "{action.name}" report.]'
    if action.user_message:
        return action.user_message[:ACTION_WORDS_MAX_CHARS]
    details = json.dumps(action.context, default=str, sort_keys=True)
    words = f'{TAP_WORDS_PREFIX}{action.name}" on a card in the app. What it carried: {details}]'
    return words[:ACTION_WORDS_MAX_CHARS]


def parse_action_words(words: str) -> tuple[str, dict[str, Any]] | None:
    """The ``(name, context)`` a tap's fixed sentence (:func:`action_words`) carries, or ``None``
    when ``words`` is not a whole one: anything the caller said, a card's own ``userMessage``, or a
    sentence cut at :data:`ACTION_WORDS_MAX_CHARS`.

    This is how a later stage reads which time or service the caller picked on a card (FR-032)
    without a second channel: the tap already reached the brain as these words.
    """
    found = _TAP_WORDS.match(words)
    if found is None:
        return None
    try:
        context = json.loads(found.group("context"))
    except ValueError:
        return None
    if not isinstance(context, dict):
        return None
    return found.group("name"), context
