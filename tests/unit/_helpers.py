"""Shared helpers for the transport unit tests.

A plain module (not ``conftest.py``) so tests can import it explicitly: ``conftest`` is loaded by
pytest as a plugin, not placed on ``sys.path`` as an importable module.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import jwt

from concierge.transport.credentials import SessionCredential, VoiceCredentialBinding
from concierge.transport.permission import (
    VOICE_ARTIFACT_AUDIENCE,
    VOICE_ARTIFACT_ISSUER,
    HmacPermissionVerifier,
)

__all__ = [
    "TEST_PERMISSION_SECRET",
    "RecordingConversationLog",
    "binding_for_tests",
    "mint_test_artifact",
    "permission_verifier_for_tests",
]

TEST_PERMISSION_SECRET = "unit-test-shared-secret-do-not-use-in-prod"
"""The ONE shared secret every test signer/verifier pair in this test suite uses.

Not a production value — this module exists only to exercise the REAL verification code path
(``HmacPermissionVerifier``) against a REAL signature, never a hand-built double that skips
verification. `squoot_be` will use a different, out-of-band secret in every real environment."""


def mint_test_artifact(
    *,
    subject: str = "user-1",
    access_token: str = "brain-bearer-token",
    expires_in: float = 60.0,
    secret: str = TEST_PERMISSION_SECRET,
    now: float | None = None,
    **extra_claims: object,
) -> str:
    """Mint a voice permission artifact — the TEST SIGNER counterpart to
    :class:`~concierge.transport.permission.HmacPermissionVerifier` (voice-concurrency-control #23).

    Mirrors exactly the claim shape ``squoot_be``'s eventual ``internal/voice`` module must
    produce (see ``permission.py``'s module docstring and ``references.md`` § API contract):
    ``sub``, ``act``, ``exp``, ``aud="voice"``, ``iss="squoot_be"``. Lives in test code, not
    ``src/``, so production never ships a signing capability — only `squoot_be` mints real
    artifacts.

    ``**extra_claims`` lets a test override/corrupt individual claims (e.g. a bad ``aud``) to
    exercise the malformed/rejected paths without hand-building a JWT from scratch.
    """
    issued_at = time.time() if now is None else now
    claims: dict[str, object] = {
        "sub": subject,
        "act": access_token,
        "iat": issued_at,
        "exp": issued_at + expires_in,
        "aud": VOICE_ARTIFACT_AUDIENCE,
        "iss": VOICE_ARTIFACT_ISSUER,
        **extra_claims,
    }
    return jwt.encode(claims, secret, algorithm="HS256")


def permission_verifier_for_tests(secret: str = TEST_PERMISSION_SECRET) -> HmacPermissionVerifier:
    """The real verifier, keyed with the same secret :func:`mint_test_artifact` signs with."""
    return HmacPermissionVerifier(secret)


def binding_for_tests(
    token: str = "tok",
    *,
    subject: str = "user-1",
    expires_at: float = 10_000.0,
    now: float = 0.0,
) -> VoiceCredentialBinding:
    """A live credential binding for tests that only need the pipeline to have *an* identity.

    Defaults to a credential comfortably unexpired against a frozen clock, so a test that is not
    about expiry never has to think about it. Tests that ARE about FR-010/FR-011 build their own
    binding with a moving clock instead of using this.
    """
    return VoiceCredentialBinding(
        SessionCredential(token=token, subject=subject, expires_at=expires_at),
        clock=lambda: now,
    )


class RecordingConversationLog:
    """A conversation log that keeps every record in memory, in arrival order.

    Satisfies ``observability.conversation_log.ConversationLog``. ``enabled=False`` models the log
    switched off: a recorder built on it must never call :meth:`write`, which ``records`` staying
    empty proves (a disabled log that silently accepted writes would not)."""

    def __init__(self, *, enabled: bool = True) -> None:
        self._enabled = enabled
        self.records: list[dict[str, Any]] = []
        self.streams: list[str] = []
        self.timestamps_ms: list[int] = []
        self.flushes: list[str | None] = []

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def dropped(self) -> int:
        return 0

    def write(self, stream: str, record: Mapping[str, Any], *, timestamp_ms: int) -> None:
        self.records.append(dict(record))
        self.streams.append(stream)
        self.timestamps_ms.append(timestamp_ms)

    def flush(self, stream: str | None = None, *, timeout_seconds: float | None = None) -> None:
        self.flushes.append(stream)

    def close(self, timeout_seconds: float = 5.0) -> None:
        return None

    def events(self, **match: Any) -> list[dict[str, Any]]:
        """The records whose fields equal every ``match`` given, in order."""
        return [r for r in self.records if all(r.get(k) == v for k, v in match.items())]
