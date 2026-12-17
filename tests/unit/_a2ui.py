"""Shared A2UI test helpers (`_spec/features/concierge-agent-ui`).

Every card a test reads is checked against the vendored ``squoot.concierge.v1`` catalog with
Google's SDK (:func:`concierge.agent_ui.catalog.check`), so a test that sees a card also proves the
app's renderer would accept it.
"""

from __future__ import annotations

from typing import Any

from concierge.agent_ui.catalog import check

CAPS: dict[str, Any] = {"1.0": {"supportedCatalogIds": ["squoot.concierge.v1"]}}
"""Renderer capabilities of an app that draws the catalog."""


def book(hold_id: str, confirmed: bool = True, **override: Any) -> dict[str, Any]:
    """The Book tap on ``hold_id``'s ConfirmBooking card, as the app sends it."""
    action: dict[str, Any] = {
        "name": "confirm",
        "surfaceId": f"confirm-{hold_id}",
        "sourceComponentId": "root",
        "timestamp": "2026-11-22T10:00:00Z",
        "context": {"hold_id": hold_id, "confirmed": confirmed},
    }
    action.update(override)
    return {"version": "1.0", "action": action}


def ordinary(name: str = "hold_slot", **context: Any) -> dict[str, Any]:
    """A tap on any other card's action."""
    return {
        "version": "1.0",
        "action": {
            "name": name,
            "surfaceId": "slots-abc",
            "sourceComponentId": "root",
            "timestamp": "2026-11-22T10:00:00Z",
            "context": dict(context),
        },
    }


def a2ui_messages(action_data: Any) -> list[dict[str, Any]]:
    """The A2UI messages of one ``action`` event's data, checked against the catalog."""
    assert isinstance(action_data, dict) and action_data.get("type") == "a2ui", action_data
    messages = action_data["data"]["messages"]
    check(messages)
    return list(messages)


def components(action_data: Any) -> list[dict[str, Any]]:
    """The components every ``createSurface`` in one ``action`` event's data carries."""
    return [
        component
        for message in a2ui_messages(action_data)
        for component in (message.get("createSurface") or {}).get("components") or []
    ]


def card_kinds(actions: list[Any]) -> list[str]:
    """Each action's card kind: a root component's name, or ``deleteSurface:<surface id>``."""
    kinds: list[str] = []
    for data in actions:
        for message in a2ui_messages(data):
            if "deleteSurface" in message:
                kinds.append(f"deleteSurface:{message['deleteSurface']['surfaceId']}")
            for component in (message.get("createSurface") or {}).get("components") or []:
                if component.get("id") == "root":
                    kinds.append(component["component"])
    return kinds
