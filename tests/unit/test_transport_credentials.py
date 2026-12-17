"""Voice session credential binding and in-session refresh (#9).

Covers:

- TC-009 / FR-009: a session is bound to one authenticated identity at start, and every turn
  presents that identity's credential — no turn executes without one.
- TC-010 / FR-010: a refresh arriving before expiry is accepted over the live session; later turns
  use the new token with no call restart.
- TC-011 / FR-011: a missed refresh ends the session gracefully with notice; no turn executes on an
  expired credential.
- TC-027 / INV-003: a refresh naming a DIFFERENT subject is refused — the session stays bound to the
  identity it was authenticated with for its whole life.

The voice stage never verifies a signature or decides what a token permits (INV-001) — that is the
brain's job, exactly as for text. These tests therefore assert *binding and lifetime* behaviour, not
authorization.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from concierge.transport.credentials import (
    CredentialExpired,
    IdentityMismatch,
    SessionCredential,
    VoiceCredentialBinding,
)

MODULE_PATH = (
    Path(__file__).resolve().parents[2] / "src" / "concierge" / "transport" / "credentials.py"
)


def _clock_seq(*values: float):
    """Fake clock returning each value in turn — mirrors session.py's ClockFn convention."""
    it = iter(values)

    def _clock() -> float:
        return next(it)

    return _clock


def _fixed_clock(value: float):
    def _clock() -> float:
        return value

    return _clock


# --- TC-009 / FR-009: bound to one identity, every turn carries a credential ---------------------


def test_binding_starts_bound_to_the_authenticating_subject() -> None:
    binding = VoiceCredentialBinding(
        SessionCredential(token="tok-1", subject="user-1", expires_at=100.0),
        clock=_fixed_clock(0.0),
    )

    assert binding.subject == "user-1"
    assert binding.bearer_token() == "tok-1"


def test_every_turn_presents_the_bound_credential() -> None:
    binding = VoiceCredentialBinding(
        SessionCredential(token="tok-1", subject="user-1", expires_at=100.0),
        clock=_clock_seq(0.0, 10.0, 20.0),
    )

    assert binding.bearer_token() == "tok-1"
    assert binding.bearer_token() == "tok-1"
    assert binding.bearer_token() == "tok-1"


def test_a_session_cannot_be_created_without_a_credential() -> None:
    """Fails closed: there is no way to express an unauthenticated voice session."""
    with pytest.raises(TypeError):
        VoiceCredentialBinding(clock=_fixed_clock(0.0))  # type: ignore[call-arg]


# --- TC-010 / FR-010: in-session refresh accepted before expiry ----------------------------------


def test_refresh_before_expiry_is_accepted_and_later_turns_use_the_new_token() -> None:
    binding = VoiceCredentialBinding(
        SessionCredential(token="tok-1", subject="user-1", expires_at=100.0),
        clock=_clock_seq(0.0, 50.0, 60.0),
    )

    assert binding.bearer_token() == "tok-1"

    binding.refresh(SessionCredential(token="tok-2", subject="user-1", expires_at=200.0))

    # Same live session — no restart, no re-handshake; the next turn simply carries the new token.
    assert binding.bearer_token() == "tok-2"
    assert binding.subject == "user-1"


def test_refresh_extends_the_usable_lifetime_of_the_session() -> None:
    binding = VoiceCredentialBinding(
        SessionCredential(token="tok-1", subject="user-1", expires_at=100.0),
        clock=_clock_seq(90.0, 150.0),
    )

    binding.refresh(SessionCredential(token="tok-2", subject="user-1", expires_at=300.0))

    # t=150 is past the ORIGINAL expiry but inside the refreshed one — the turn proceeds.
    assert binding.bearer_token() == "tok-2"


# --- TC-011 / FR-011: missed refresh ends the session, no turn past expiry -----------------------


def test_turn_past_expiry_is_refused_rather_than_executed() -> None:
    binding = VoiceCredentialBinding(
        SessionCredential(token="tok-1", subject="user-1", expires_at=100.0),
        clock=_fixed_clock(100.1),
    )

    with pytest.raises(CredentialExpired) as excinfo:
        binding.bearer_token()

    # Carries a user-facing notice so the caller can speak/show it rather than dropping silently.
    assert excinfo.value.notice
    assert binding.expired is True


def test_expiry_is_inclusive_of_the_expiry_instant() -> None:
    """At exactly ``expires_at`` the credential is already dead — never execute on the boundary."""
    binding = VoiceCredentialBinding(
        SessionCredential(token="tok-1", subject="user-1", expires_at=100.0),
        clock=_fixed_clock(100.0),
    )

    with pytest.raises(CredentialExpired):
        binding.bearer_token()


def test_refresh_after_expiry_is_refused() -> None:
    """Once expired the session is over — a late refresh must not silently resurrect it."""
    binding = VoiceCredentialBinding(
        SessionCredential(token="tok-1", subject="user-1", expires_at=100.0),
        clock=_fixed_clock(150.0),
    )

    with pytest.raises(CredentialExpired):
        binding.refresh(SessionCredential(token="tok-2", subject="user-1", expires_at=300.0))


def test_needs_refresh_warns_before_expiry_so_the_client_can_rotate() -> None:
    binding = VoiceCredentialBinding(
        SessionCredential(token="tok-1", subject="user-1", expires_at=100.0),
        clock=_clock_seq(50.0, 95.0),
        refresh_margin_seconds=10.0,
    )

    assert binding.needs_refresh() is False  # t=50, 50s of life left
    assert binding.needs_refresh() is True  # t=95, inside the 10s margin


# --- TC-027 / INV-003: one identity for the session's whole life ---------------------------------


def test_refresh_naming_a_different_subject_is_refused() -> None:
    binding = VoiceCredentialBinding(
        SessionCredential(token="tok-1", subject="user-1", expires_at=100.0),
        clock=_fixed_clock(50.0),
    )

    with pytest.raises(IdentityMismatch):
        binding.refresh(SessionCredential(token="tok-evil", subject="user-2", expires_at=300.0))


def test_a_refused_rebind_leaves_the_original_binding_intact() -> None:
    """A rejected rebind must not corrupt the session — the original credential still serves."""
    binding = VoiceCredentialBinding(
        SessionCredential(token="tok-1", subject="user-1", expires_at=100.0),
        clock=_fixed_clock(50.0),
    )

    with pytest.raises(IdentityMismatch):
        binding.refresh(SessionCredential(token="tok-evil", subject="user-2", expires_at=300.0))

    assert binding.subject == "user-1"
    assert binding.bearer_token() == "tok-1"


# --- INV-001: no identity/permission logic, no brain import --------------------------------------


def test_module_never_verifies_or_interprets_the_credential() -> None:
    """The voice stage binds and forwards a token; it never validates a signature or reads claims.

    Signature verification is the brain's job (``api/auth.py``, JWKS at P2) — a voice stage that
    started interpreting tokens would be exactly the identity logic INV-001 forbids.
    """
    source = MODULE_PATH.read_text()
    tree = ast.parse(source)

    banned_calls = {"decode", "verify", "jwt", "b64decode", "urlsafe_b64decode"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = (
                func.attr
                if isinstance(func, ast.Attribute)
                else func.id
                if isinstance(func, ast.Name)
                else ""
            )
            assert name.lower() not in banned_calls, (
                f"credentials.py calls {name!r} — the voice stage must never decode or verify a "
                "token; it binds and forwards one (INV-001)."
            )

        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("concierge.brain"), (
                "credentials.py imports concierge.brain — the brain is consumed over HTTP only"
            )
