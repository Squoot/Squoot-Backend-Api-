"""FR-008a: every tool in the catalog maps to exactly one ADR-0013 scope (TC-014).

Declaration only — this file does not assert enforcement (that is T-4b/#118). It exists so that
adding a tool to ``build_tools`` without adding it to ``TOOL_SCOPES`` fails the suite, rather than
the map silently drifting out of sync with the catalog it claims to describe.
"""

from __future__ import annotations

from datetime import UTC, datetime

from concierge.tools import TOOL_SCOPES, build_tools
from concierge.tools.backend import StubBackend

# The scopes ADR-0013 defines (docs/adr/0013*.md, `scopes[]` claim) — verbatim, not inferred:
# its four, plus `calendar:read`, added by ADR-0008's 2026-10-31 addendum for the calendar read
# (squoot-calendar FR-039, Orkateq/squoot#1704), and `calendar:write`, added by its 2026-11-06
# addendum for writes to the caller's own calendar items (concierge-calendar-write, #233).
ADR_0013_SCOPES = frozenset(
    {
        "availability:read",
        "bookings:read",
        "bookings:write",
        "waitlist:write",
        "calendar:read",
        "calendar:write",
    }
)

NOW = datetime(2026, 8, 21, 9, 0, tzinfo=UTC)


def _catalog_tool_names() -> set[str]:
    return {t.name for t in build_tools(StubBackend(now=NOW))}


def test_tc014_every_catalog_tool_has_exactly_one_scope() -> None:
    """Driven off the real catalog, not a second hand-maintained list — a new tool with no entry
    in TOOL_SCOPES fails this rather than passing silently.
    """
    catalog = _catalog_tool_names()
    assert catalog, "the catalog produced no tools — check build_tools() itself"
    assert set(TOOL_SCOPES) == catalog, (
        f"TOOL_SCOPES is out of sync with the tool catalog: "
        f"missing={catalog - set(TOOL_SCOPES)!r} extra={set(TOOL_SCOPES) - catalog!r}"
    )


def test_tc014_every_mapped_scope_is_one_of_adr_0013s_four() -> None:
    for tool_name, scope in TOOL_SCOPES.items():
        assert scope in ADR_0013_SCOPES, f"{tool_name!r} maps to unknown scope {scope!r}"


def test_tc014_get_availability_maps_to_availability_read() -> None:
    """FR-008a names this one explicitly: it stays the one read this feature puts out of scope,
    but the mapping must still exist.
    """
    assert TOOL_SCOPES["get_availability"] == "availability:read"
