"""The concierge's cards and taps as Google A2UI 1.0 (`_spec/features/concierge-agent-ui`).

Revises the platform's action protocol D1.15 (2026-11-22). Every card leaves as A2UI messages for
the Squoot catalog ``squoot.concierge.v1`` inside one Squoot message
``{"type": "a2ui", "data": {"messages": [...]}}`` (FR-001), checked against the vendored catalog
before it leaves (FR-002, :mod:`concierge.agent_ui.catalog`), and only to a client whose renderer
capabilities list the catalog (FR-003). A tap comes back as an A2UI ``action``
(:mod:`concierge.agent_ui.actions`); only the Book action on the armed hold's confirm card books
(FR-020, D1.8).

This package imports neither the brain nor the transport, so both the chat route and the voice line
(which must never import the brain, INV-003) build the same confirm card from it.
"""

from __future__ import annotations

import json
from typing import Any

__all__ = [
    "A2UI_MESSAGE_TYPE",
    "APPROVAL_COMPONENT_ID",
    "APPROVAL_REPORT_ACTION_NAME",
    "PAYMENT_METHOD_APP_CHOOSES",
    "CATALOG_ID",
    "CONFIRM_ACTION_NAME",
    "CONFIRM_COMPONENT_ID",
    "PAYMENT_REPORT_ACTION_NAME",
    "PROTOCOL_VERSION",
    "approval_surface_id",
    "booking_surface_id",
    "confirm_surface_id",
    "delete_surface",
    "envelope",
    "for_history",
    "hold_of_approval_surface",
    "hold_of_confirm_surface",
    "supports_catalog",
]

CATALOG_ID = "squoot.concierge.v1"
"""The one catalog the app registers (iOS FR-020); a breaking change gets a new id (iOS A3)."""

PROTOCOL_VERSION = "1.0"
"""A2UI's wire ``version`` for 1.0 (``agent_to_renderer.json``: ``"const": "1.0"``)."""

A2UI_MESSAGE_TYPE = "a2ui"
"""The Squoot message type that carries A2UI messages, in today's ``{type, data}`` shape (iOS A2)."""

CONFIRM_ACTION_NAME = "confirm"
"""The ConfirmBooking card's Book action name (iOS FR-023). Only that card sends it as the gate."""

PAYMENT_REPORT_ACTION_NAME = "payment_report"
"""What the app sends, on the confirm card's own surface, once a card payment ended (concierge-
prepaid-checkout FR-009, A7). It is never ``confirm``: it answers no gate by being a yes."""

PAYMENT_METHOD_APP_CHOOSES = "app_chooses"
"""The payment card's ``method`` when the brain cannot know which one the app has selected: the
app shows the method it holds (voice-gateway-relay-only FR-037). The brain never holds a card
detail (INV-004)."""

APPROVAL_REPORT_ACTION_NAME = "approval_report"
"""What the app sends, on the approval request's own surface, once the caller's approval of a held
booking ended without the booking going on to payment (voice-gateway-relay-only FR-040). It is
never ``confirm`` and never a yes: it answers no gate by being one (the commit stays behind the
payment report, or behind #275's approval for a free hold)."""

CONFIRM_COMPONENT_ID = "root"
"""The ConfirmBooking component's id on its surface: the surface's root (A1)."""

APPROVAL_COMPONENT_ID = "root"
"""The ApprovalRequest component's id on its surface: the surface's root."""

_CONFIRM_SURFACE_PREFIX = "confirm-"
_APPROVAL_SURFACE_PREFIX = "approve-"
_BOOKING_SURFACE_PREFIX = "booking-"


def confirm_surface_id(hold_id: str) -> str:
    """The confirm card's surface id for ``hold_id``: the same on every channel and in the Go
    gateway, so a re-ask replaces the same card and a tap names the hold it was for (FR-015, A1)."""
    return f"{_CONFIRM_SURFACE_PREFIX}{hold_id}"


def approval_surface_id(hold_id: str) -> str:
    """The approval request's surface id for ``hold_id``: the same every time it is sent, so a
    repeated request replaces the one on screen and a report names the hold it was for."""
    return f"{_APPROVAL_SURFACE_PREFIX}{hold_id}"


def hold_of_approval_surface(surface_id: object) -> str | None:
    """The hold an approval request's surface id names, or ``None`` for any other surface."""
    if not isinstance(surface_id, str) or not surface_id.startswith(_APPROVAL_SURFACE_PREFIX):
        return None
    hold_id = surface_id[len(_APPROVAL_SURFACE_PREFIX) :]
    return hold_id or None


def booking_surface_id(hold_id: str) -> str:
    """The booking summary's surface id for the committed ``hold_id`` (FR-015, A1)."""
    return f"{_BOOKING_SURFACE_PREFIX}{hold_id}"


def hold_of_confirm_surface(surface_id: object) -> str | None:
    """The hold a confirm card's surface id names, or ``None`` for any other surface."""
    if not isinstance(surface_id, str) or not surface_id.startswith(_CONFIRM_SURFACE_PREFIX):
        return None
    hold_id = surface_id[len(_CONFIRM_SURFACE_PREFIX) :]
    return hold_id or None


def supports_catalog(capabilities: object) -> bool:
    """Whether A2UI renderer capabilities list :data:`CATALOG_ID` for 1.0 (FR-003).

    ``{"1.0": {"supportedCatalogIds": [...]}}`` (``renderer_capabilities.json``). Anything else —
    absent, malformed, another version only — is a client that draws no card.
    """
    if not isinstance(capabilities, dict):
        return False
    version = capabilities.get(PROTOCOL_VERSION)
    if not isinstance(version, dict):
        return False
    ids = version.get("supportedCatalogIds")
    return isinstance(ids, list) and CATALOG_ID in ids


def envelope(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """The Squoot message that carries ``messages`` (FR-001). Unchecked: see
    :func:`concierge.agent_ui.catalog.checked`."""
    return {"type": A2UI_MESSAGE_TYPE, "data": {"messages": list(messages)}}


def delete_surface(surface_id: str) -> dict[str, Any]:
    """The A2UI message that takes a card down (FR-014)."""
    return {"version": PROTOCOL_VERSION, "deleteSurface": {"surfaceId": surface_id}}


HISTORY_MAX_MESSAGES = 50
"""squoot_be's limit on one history message's ``a2ui``: at most this many A2UI messages."""

HISTORY_MAX_BYTES = 64 * 1024
"""squoot_be's limit on one history message's ``a2ui``, as JSON."""


def for_history(messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """The A2UI messages a concierge history message carries (squoot_be ``a2ui``, AUI-4), or
    ``None`` when there are none or they exceed squoot_be's limits, so a reopened chat redraws the
    cards the reply was sent with (iOS FR-014). Over the limits nothing is sent rather than a part:
    a half card list would redraw a different answer."""
    if not messages or len(messages) > HISTORY_MAX_MESSAGES:
        return None
    if len(json.dumps(messages, separators=(",", ":")).encode()) > HISTORY_MAX_BYTES:
        return None
    return list(messages)
