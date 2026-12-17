"""The options a conversation last showed, found again in its own history (``show_last_options``).

Dev call d3a55502 (2026-11-27): a caller who could not see a card had no way to get it back. A
VenueList or SlotPicker card is built only from a ``search_providers`` or ``get_availability`` result
of the same turn (``api._cards_for_tool``). The result itself is still in the thread's checkpoint,
so showing the options again needs no backend call: this finds that result, and the API builds its
cards from it exactly as it did the first time.

Pure: it reads messages and nothing else — no backend, no identity, no handle store. The history
reaches the tool out-of-band (:data:`THREAD_MESSAGES_CONFIG_KEY`), set by the graph's ``gate`` for
this one tool, never by the model.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from concierge.agent_ui.cards import providers_of, slot_pickers

__all__ = [
    "OPTION_KINDS",
    "OPTION_SOURCE_TOOLS",
    "OPTION_TOOLS",
    "SHOW_LAST_OPTIONS",
    "THREAD_MESSAGES_CONFIG_KEY",
    "THREAD_READING_TOOLS",
    "LastOptions",
    "last_options",
    "option_kind",
    "with_thread_messages",
]

SHOW_LAST_OPTIONS = "show_last_options"
"""The tool's name, shared by the graph (which hands it the history) and the API (which draws)."""

THREAD_MESSAGES_CONFIG_KEY = "concierge_thread_messages"
"""Key under which ``gate`` passes the thread's messages to ``show_last_options`` in the config's
``configurable`` map: out-of-band like the principal, so the model can neither see nor shape it.
A list, so LangChain never copies it into tracing metadata (only primitives are)."""

OPTION_TOOLS = frozenset({"search_providers", "get_availability", "find_openings"})
"""The tools whose results are drawn as options: VenueList, SlotPicker and service cards."""

OPTION_SOURCE_TOOLS = frozenset({*OPTION_TOOLS, "get_service_pricing"})
"""Every result ``show_last_options`` can show again: the options above and a venue's service
menu (dev chat 66016a6d: "the services are back on your screen" had no way to send them)."""

THREAD_READING_TOOLS = frozenset({SHOW_LAST_OPTIONS, "find_openings", "remember_preference"})
"""The tools the graph's ``gate`` hands the thread's messages to, out-of-band: showing the last
options again, the booking search's ask-first check (`concierge-ask-first-booking` FR-001), and
saving a stated preference, which must be in the caller's own words (concierge-agent-parity
FR-041)."""


CARD_OFFERS = frozenset({"times", "venues", "services"})
"""The ``find_openings`` offers that are drawn as a card (`concierge-ask-first-booking` FR-008..
FR-010); one time and nothing free are said, not drawn."""


OPTION_KINDS = {"places": "place", "times": "time", "services": "service"}
"""What the caller can ask to see again (``show_last_options``'s ``what``), by the kind of card."""

_OFFER_KIND = {"times": "time", "venues": "place", "services": "service"}


class LastOptions:
    """The latest options result in a conversation: its tool, call id, and what it offered."""

    def __init__(self, tool: str, tool_call_id: str, names: list[str], kind: str = "") -> None:
        self.tool = tool
        self.tool_call_id = tool_call_id
        self.names = names
        """Venue names for a search, service names for a menu; empty for times."""
        self.kind = kind
        """``"place"``, ``"time"`` or ``"service"``: the card the result is drawn as."""


def with_thread_messages(config: Any, messages: Sequence[Any]) -> Any:
    """``config`` with the thread's ``messages`` added out-of-band, for ``show_last_options``."""
    configurable = {**((config or {}).get("configurable") or {})}
    configurable[THREAD_MESSAGES_CONFIG_KEY] = list(messages)
    return {**(config or {}), "configurable": configurable}


def _parsed(content: Any) -> Any:
    if not isinstance(content, str):
        return content
    try:
        return json.loads(content)
    except ValueError:
        return None


def _services(data: Any) -> list[str]:
    """The distinct service names of a ``get_service_pricing`` result, in its order."""
    if not isinstance(data, list):
        return []
    names = [
        row["service"].strip()
        for row in data
        if isinstance(row, dict) and isinstance(row.get("service"), str) and row["service"].strip()
    ]
    return list(dict.fromkeys(names))


def option_kind(message: Any) -> str | None:
    """The kind of option card a tool result is drawn as: ``"place"``, ``"time"`` or
    ``"service"``, or ``None`` when it draws none (a refusal, nothing found, one service)."""
    name = getattr(message, "name", None)
    if name not in OPTION_SOURCE_TOOLS or not getattr(message, "tool_call_id", None):
        return None
    data = _parsed(getattr(message, "content", None))
    if name == "find_openings":
        offer = data.get("offer") if isinstance(data, dict) else None
        return _OFFER_KIND.get(str(offer)) if offer in CARD_OFFERS else None
    if name == "search_providers":
        return "place" if providers_of(data) else None
    if name == "get_service_pricing":
        return "service" if len(_services(data)) >= 2 else None
    # The venue name only gates the card; the API supplies the real one when it draws.
    return "time" if slot_pickers(data, "-") else None


def last_options(messages: Sequence[Any], what: str | None = None) -> LastOptions | None:
    """The newest result that offered something the app draws as a choice: venues, times or a
    venue's services. ``what`` (``places``, ``times`` or ``services``) asks for the newest of that
    kind only. ``None`` when the conversation has none left (none yet, or trimmed out of the
    history). A refusal or an empty result is prose or offers nothing, and is passed over for the
    one before it."""
    wanted = OPTION_KINDS.get(what or "")
    for message in reversed(list(messages)):
        kind = option_kind(message)
        if kind is None or (wanted is not None and kind != wanted):
            continue
        name, call_id = str(message.name), str(message.tool_call_id)
        data = _parsed(getattr(message, "content", None))
        if name == "find_openings":
            venues = [
                str(row.get("name")).strip()
                for row in data.get("openings") or []
                if isinstance(row, dict) and row.get("name")
            ]
            return LastOptions(name, call_id, venues if len(venues) > 1 else [], kind)
        if name == "search_providers":
            return LastOptions(
                name, call_id, [str(r["name"]).strip() for r in providers_of(data)], kind
            )
        if name == "get_service_pricing":
            return LastOptions(name, call_id, _services(data), kind)
        return LastOptions(name, call_id, [], kind)
    return None
