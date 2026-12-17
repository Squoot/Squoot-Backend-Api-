"""The vendored ``squoot.concierge.v1`` catalog and the check every card passes before it leaves
(FR-002, FR-050).

The catalog file is the iOS app's (``squoot_ios`` ``_spec/references/concierge-agent-ui/``), copied
here unchanged under its catalog id; a breaking change arrives as a new id and a new file (iOS A3).
Each outbound payload is checked by Google's agent SDK the way a renderer holding the catalog would
(``a2ui.utils.renderer_state.validate_payload``): an unknown component, a missing required field, a
bad binding or a function the catalog lacks is refused here, before the app ever sees it.

A refused card is dropped with a log line and never fails the turn (INV-005). The log line names
the card, the SDK's error type, code and JSON path only: an SDK message can quote a value, and a
value can be a person's (INV-004).
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from concierge.agent_ui import CATALOG_ID, envelope

if TYPE_CHECKING:
    from a2ui.core import CatalogApi

__all__ = ["CATALOG_PATH", "CardRefused", "catalog", "check", "checked"]

logger = logging.getLogger(__name__)

CATALOG_PATH = Path(__file__).parent / "catalogs" / f"{CATALOG_ID}.json"
"""The vendored catalog, named for its id (FR-050)."""


class CardRefused(Exception):
    """A payload a renderer holding the catalog would reject."""

    def __init__(self, kind: str, code: str | None, path: str | None) -> None:
        super().__init__(f"{kind} code={code} path={path}")
        self.kind = kind
        self.code = code
        self.path = path


@functools.cache
def catalog() -> CatalogApi:
    """The catalog, loaded once per process."""
    from a2ui.processor.catalog_config import CatalogConfig

    loaded = CatalogConfig.from_path(str(CATALOG_PATH)).transformed_catalog
    if loaded.catalog_id != CATALOG_ID:
        raise ValueError(f"vendored catalog is {loaded.catalog_id!r}, expected {CATALOG_ID!r}")
    return loaded


def check(messages: list[dict[str, Any]]) -> None:
    """Raise :class:`CardRefused` unless a renderer holding the catalog would accept
    ``messages`` (one Squoot message's worth, applied together)."""
    from a2ui.utils.renderer_state import validate_payload

    try:
        validate_payload([catalog()], messages)
    except Exception as exc:
        raise CardRefused(
            type(exc).__name__,
            _str_attr(exc, "code"),
            _str_attr(exc, "path"),
        ) from exc


def checked(messages: list[dict[str, Any]], *, card: str) -> dict[str, Any] | None:
    """The Squoot ``a2ui`` message carrying ``messages`` if they pass the check, else ``None`` with
    a log line naming ``card`` (FR-002, INV-005)."""
    try:
        check(messages)
    except CardRefused as refused:
        logger.warning(
            "agent ui: %s card not sent (%s code=%s path=%s)",
            card,
            refused.kind,
            refused.code,
            refused.path,
        )
        return None
    return envelope(messages)


def _str_attr(exc: BaseException, name: str) -> str | None:
    value = getattr(exc, name, None)
    return str(value) if value is not None else None
