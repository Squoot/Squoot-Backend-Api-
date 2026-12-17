"""Switching the Phase 1 capabilities on or off for one eval run (concierge-agent-parity FR-015).

``--with memory,verifier,skills`` names the capabilities a run turns on; every capability it does
not name is turned off, so a run without ``--with`` is a true baseline whatever the shell exports.
Each capability is a ``Settings`` flag, set through its own environment variable for the run and
restored afterwards. The settings singleton is cleared on the way in and out, because the graph
reads ``get_settings()`` on every turn and a cached one would keep the shell's values.

The record stamps what the settings actually read back during the run, not what was asked for:
a capability whose ``Settings`` field this build lacks cannot be turned on, and asking for it is
refused rather than stamped as on (an env var no field reads is silently ignored — CONVENTIONS.md).
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterable, Iterator
from typing import Any

#: Capability name -> (``Settings`` field, environment variable).
CAPABILITIES: dict[str, tuple[str, str]] = {
    "memory": ("caller_memory_enabled", "CONCIERGE_CALLER_MEMORY_ENABLED"),
    "verifier": ("reply_grounding_enabled", "CONCIERGE_REPLY_GROUNDING_ENABLED"),
    "skills": ("prompt_skills_enabled", "CONCIERGE_PROMPT_SKILLS_ENABLED"),
    "tools": ("compact_tool_schemas_enabled", "CONCIERGE_COMPACT_TOOL_SCHEMAS_ENABLED"),
}

#: Capabilities added after the Phase 1 records were stamped (concierge-agent-parity Phase 1b).
#: Switched like the four above, but stamped only when on, so a baseline record still stamps
#: exactly the four keys every earlier record carries and stays comparable with them.
LATER_CAPABILITIES: dict[str, tuple[str, str]] = {
    "preferences": ("learned_preferences_enabled", "CONCIERGE_LEARNED_PREFERENCES_ENABLED"),
    "spoken": ("spoken_replies_enabled", "CONCIERGE_SPOKEN_REPLIES_ENABLED"),
}


def _all_capabilities() -> dict[str, tuple[str, str]]:
    """Every switchable capability, read when asked (a test may patch either map)."""
    return {**CAPABILITIES, **LATER_CAPABILITIES}


class CapabilityError(ValueError):
    """A ``--with`` value names a capability that does not exist, or this build cannot turn on."""


def parse_with(value: str | None) -> frozenset[str]:
    """``"memory,verifier"`` -> ``{"memory", "verifier"}``. Empty, ``None`` or ``"none"`` is no
    capability. An unknown name raises :class:`CapabilityError`."""
    if value is None:
        return frozenset()
    names = {part.strip().lower() for part in value.split(",") if part.strip()}
    names.discard("none")
    unknown = sorted(names - set(_all_capabilities()))
    if unknown:
        raise CapabilityError(
            f"unknown capability {', '.join(unknown)}: choose from {', '.join(_all_capabilities())}"
        )
    return frozenset(names)


def stamp_flags(settings: Any = None) -> dict[str, bool]:
    """Which capabilities ``settings`` (the live singleton by default) has on. A capability whose
    field this build lacks reads as off."""
    if settings is None:
        from concierge.config import get_settings

        settings = get_settings()
    stamped = {
        name: bool(getattr(settings, field, False)) for name, (field, _) in CAPABILITIES.items()
    }
    for name, (field, _) in LATER_CAPABILITIES.items():
        if getattr(settings, field, False):
            stamped[name] = True
    return stamped


@contextlib.contextmanager
def capabilities_applied(on: Iterable[str]) -> Iterator[dict[str, bool]]:
    """Run the body with exactly the capabilities in ``on`` switched on; yields the stamped flags.

    Raises :class:`CapabilityError`, changing nothing, when a named capability has no ``Settings``
    field in this build.
    """
    from concierge.config import Settings, get_settings

    env = os.environ
    wanted = frozenset(on)
    missing = sorted(n for n in wanted if _all_capabilities()[n][0] not in Settings.model_fields)
    if missing:
        raise CapabilityError(
            f"capability {', '.join(missing)} is not in this build (no Settings field "
            f"{', '.join(_all_capabilities()[n][0] for n in missing)})"
        )
    saved = {var: env.get(var) for _, var in _all_capabilities().values()}
    try:
        for name, (_, var) in _all_capabilities().items():
            env[var] = "true" if name in wanted else "false"
        get_settings.cache_clear()
        flags = stamp_flags(get_settings())
        unapplied = sorted(n for n in wanted if not flags.get(n))
        if unapplied:
            raise CapabilityError(f"capability {', '.join(unapplied)} did not switch on")
        yield flags
    finally:
        for var, value in saved.items():
            if value is None:
                env.pop(var, None)
            else:
                env[var] = value
        get_settings.cache_clear()
