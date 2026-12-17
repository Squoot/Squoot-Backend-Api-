"""The SC-003 enumerated detector — shared by every T-6 vendor-boundary assertion.

Not a test module (no ``test_`` prefix; pytest's default ``python_files`` glob does not collect
it), so importing it from a test file adds no collected item and cannot be mistaken for a rival
detector to the one ``test_handle_substitution.py`` (TC-023/TC-024) already exercises inline —
this module generalises that exact same idea (compare an enumerated *value* set against everything
serialised into a vendor-bound payload) to the "a whole conversation", not "one record", shape
SC-003 asks for, and adds the credential half (INV-004) the substitution test never had to cover.

**What counts as an identifier here.** ``concierge.tools.handles.IDENTIFIER_FIELDS`` is FR-017's
own enumerated list — reusing it is the point of "checked by the enumerated detector" in SC-003's
wording, rather than a second, independently-maintained list that could quietly drift from the one
the substitution seam actually reads.

**What counts as a credential here (INV-004).** Enumerated by reading, not guessing:
``Principal.access_token`` (the user-scoped bearer forwarded to the backend, ``tools/principal.py``)
and every provider secret ``config/__init__.py`` binds a ``Settings`` field for (Bedrock/OpenAI/
Mantle API keys, the delegation-token signing material). There is no "generic-looking secret"
heuristic here for the same reason ``looks_like_a_handle`` is a prefix check and not a heuristic:
classification must stay mechanical, or the detector itself becomes the thing to argue about.
"""

from __future__ import annotations

from concierge.config import get_settings
from concierge.tools.handles import IDENTIFIER_FIELDS

# Fields on the shapes this module's callers construct that are POSITIONAL identifier-carrying
# columns without necessarily naming an ``IDENTIFIER_FIELDS`` key in a dict — used to build a value
# set from typed records so a caller need not manually reflect every dataclass/model.
_IDENTIFIER_FIELD_NAMES = frozenset(IDENTIFIER_FIELDS)


def identifier_values(*records: object) -> set[str]:
    """Every value an enumerated identifier FIELD holds across ``records``.

    Each record may be a ``dict`` (already-serialised, e.g. from ``model_dump``) or any object
    exposing the field names as attributes (a pydantic model, a dataclass). Values that are
    ``None``/absent are skipped — there is nothing to detect.
    """
    values: set[str] = set()
    for record in records:
        for field in _IDENTIFIER_FIELD_NAMES:
            if isinstance(record, dict):
                value = record.get(field)
            else:
                value = getattr(record, field, None)
            if isinstance(value, str) and value:
                values.add(value)
    return values


def assert_no_identifier_reached_the_vendor(
    vendor_payload: str, *identifier_records: object
) -> None:
    """SC-003/INV-003: none of the enumerated identifier values appear anywhere in
    ``vendor_payload`` (typically ``str(everything the scripted model's ``ainvoke`` ever saw)``).

    Raises with the offending value(s) named, rather than a bare assert, so a failure here says
    exactly which identifier leaked instead of just "assertion failed".
    """
    leaked = {value for value in identifier_values(*identifier_records) if value in vendor_payload}
    assert not leaked, f"identifier value(s) reached the vendor payload: {sorted(leaked)}"


# --- INV-004: credentials --------------------------------------------------------------------


_CREDENTIAL_SETTINGS_FIELDS = (
    "openai_api_key",
    "openai_direct_api_key",
    "deepseek_api_key",
    "anthropic_api_key",
    "realtime_api_key",
    "delegation_token_secret",
    "delegation_token_secret_previous",
    "voice_service_secret",
    "voice_permission_secret",
    "langfuse_secret_key",
)


def credential_values() -> set[str]:
    """Every value this process treats as a credential, read from where credentials actually live
    (``Settings``, ``config/__init__.py``) rather than invented — see the module docstring's
    INV-004 section. Every name here is a real ``Settings`` field at the time this was written;
    grepped, not guessed (this repo's own recorded rule: an injected name no field reads is
    silently ignored, so the inverse check — does the field exist — matters here too).

    A credential nobody configured in this run (e.g. no ``openai_api_key`` set in dev) contributes
    nothing, which is correct: an absent secret cannot leak.
    """
    settings = get_settings()
    return {
        value
        for name in _CREDENTIAL_SETTINGS_FIELDS
        if isinstance(value := getattr(settings, name, None), str) and value
    }


def assert_no_credential_reached_the_vendor(vendor_payload: str, *extra_credentials: str) -> None:
    """INV-004: none of this process's known credentials (provider API keys read from ``Settings``,
    plus any ``extra_credentials`` the caller names explicitly — e.g. a ``Principal.access_token``
    used in the scenario under test) appear in ``vendor_payload``.
    """
    all_credentials = credential_values() | {c for c in extra_credentials if c}
    leaked = {c for c in all_credentials if c in vendor_payload}
    assert not leaked, "credential value(s) reached the vendor payload"
