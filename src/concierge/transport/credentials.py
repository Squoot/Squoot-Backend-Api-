"""Voice session credential binding and in-session refresh (#9).

A voice call outlives a short-lived JWT: the user keeps talking, the token expires mid-conversation.
This module binds a session to the identity it was authenticated with, accepts a refreshed
credential over the *live* session (so the call never restarts), and refuses to let a turn run once
the credential is dead.

INV-001: this is transport-only. It NEVER verifies a signature, decodes claims, or decides what a
token permits — those are the brain's job (``api/auth.py``, JWKS at P2). The voice stage holds an
opaque string, remembers which subject it belongs to, and hands it to the bridge per turn. That is
deliberately the whole of it: a voice stage that started interpreting tokens would be exactly the
identity logic INV-001 forbids, and it would be a second place to get authorization wrong.

The subject is supplied by whoever authenticated the session handshake (#13's entrypoint), not
parsed out of the token here — same reason.

Config seam: like every other ``transport/`` module, this one never imports ``concierge.config``;
the clock and refresh margin arrive as constructor arguments.

Requirements, mapped:

- **FR-009** — :class:`VoiceCredentialBinding` cannot be constructed without a credential, so an
  unauthenticated voice session is unexpressible rather than merely refused; every turn reads the
  token through :meth:`bearer_token`, which fails closed once expired.
- **FR-010** — :meth:`refresh` swaps the credential in place on the live binding;
  :meth:`refresh_until` is the form a client refresh arrives in (an absolute POSIX deadline).
- **FR-011** — :meth:`bearer_token` raises :class:`CredentialExpired` (carrying a user-facing
  notice) rather than returning a dead token, so the caller ends the session with a spoken/visible
  message instead of silently failing a turn.
- **INV-003** — :meth:`refresh` refuses a credential naming a different subject
  (:class:`IdentityMismatch`), leaving the original binding untouched: one session, one identity,
  for its whole life.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

__all__ = [
    "CredentialExpired",
    "IdentityMismatch",
    "SessionCredential",
    "VoiceCredentialBinding",
]

logger = logging.getLogger(__name__)

ClockFn = Callable[[], float]
"""Returns monotonic-ish seconds on the same scale as ``SessionCredential.expires_at``.

Injected exactly like ``session.py``'s clock so expiry tests need no real sleeps.
"""

DEFAULT_REFRESH_MARGIN_SECONDS = 30.0
"""How long before expiry :meth:`VoiceCredentialBinding.needs_refresh` starts asking for a new
token — enough for a client round trip on a bad mobile link, without rotating constantly."""


@dataclass(frozen=True, slots=True)
class SessionCredential:
    """One bearer credential for a voice session.

    ``token`` is opaque here — this module never looks inside it. ``subject`` is who the session
    handshake resolved the caller to be, supplied by the caller, not parsed from the token.
    """

    token: str
    subject: str
    expires_at: float


class CredentialExpired(Exception):
    """The session's credential is dead; no further turn may run on it (FR-011).

    Carries ``notice`` so the caller can *say* something rather than dropping the call silently —
    "graceful end with notice" is the requirement, not merely "stop".
    """

    def __init__(self, subject: str, *, notice: str | None = None) -> None:
        self.subject = subject
        self.notice = notice or (
            "Your session has timed out for security. Please start a new call to continue."
        )
        super().__init__(f"credential for subject {subject!r} has expired")


class IdentityMismatch(Exception):
    """A refresh named a different subject than the session is bound to (INV-003).

    This is a rebind attempt, not a routine failure: honouring it would let one call switch users
    mid-conversation, which no downstream check would catch because the brain trusts whatever
    credential the bridge presents.
    """

    def __init__(self, bound_subject: str, offered_subject: str) -> None:
        self.bound_subject = bound_subject
        self.offered_subject = offered_subject
        super().__init__(
            f"refresh names subject {offered_subject!r} but the session is bound to "
            f"{bound_subject!r} — refusing to rebind"
        )


class VoiceCredentialBinding:
    """Binds one voice session to one identity, for the session's whole life.

    Not thread-safe by design: a session is driven by a single pipeline task, matching the rest of
    ``transport/``.
    """

    def __init__(
        self,
        credential: SessionCredential,
        *,
        clock: ClockFn,
        refresh_margin_seconds: float = DEFAULT_REFRESH_MARGIN_SECONDS,
        expiry_is_own: bool = True,
    ) -> None:
        self._credential = credential
        self.expiry_is_own = expiry_is_own
        """False when ``expires_at`` is a stand-in for a credential that carried no expiry of its
        own (``VoicePermissionArtifact.expiry_is_credentials_own``): such a credential is never
        what ends a call that is down in its grace window (T-11, EC-016)."""
        self._clock = clock
        self._refresh_margin_seconds = refresh_margin_seconds
        # Captured once at construction: the identity this session is bound to. A refresh may
        # replace the token but never this (INV-003).
        self._subject = credential.subject

    @property
    def subject(self) -> str:
        """The one identity this session is bound to, for its whole life."""
        return self._subject

    @property
    def expired(self) -> bool:
        """True once the current credential is dead. Inclusive of the expiry instant."""
        return self._clock() >= self._credential.expires_at

    def needs_refresh(self) -> bool:
        """True once the credential is close enough to expiry to warrant asking the client.

        The caller (#13's entrypoint / the RTVI layer) prompts the app to rotate; this module only
        reports the condition — it has no channel of its own.
        """
        return self._clock() >= self._credential.expires_at - self._refresh_margin_seconds

    def bearer_token(self) -> str:
        """The token to present on the next brain turn (FR-009).

        Fails closed: raises :class:`CredentialExpired` rather than returning a dead token, so a
        turn can never execute past expiry (FR-011, SC-009).
        """
        if self.expired:
            raise CredentialExpired(self._subject)
        return self._credential.token

    def refresh(self, credential: SessionCredential) -> None:
        """Accept a refreshed credential over the live session (FR-010).

        Refuses a credential for a different subject (:class:`IdentityMismatch`, INV-003) and a
        refresh that arrives after the session already expired — once the session is over, a late
        token must not silently resurrect it.
        """
        if credential.subject != self._subject:
            logger.warning(
                "refusing voice credential refresh: bound to %r, offered %r",
                self._subject,
                credential.subject,
            )
            raise IdentityMismatch(self._subject, credential.subject)

        if self.expired:
            raise CredentialExpired(self._subject)

        self._credential = credential

    @property
    def expires_at(self) -> float:
        """When the current credential dies, on this binding's clock (T-11, EC-016)."""
        return self._credential.expires_at

    def adopt(self, credential: SessionCredential, *, expiry_is_own: bool = True) -> None:
        """Replace the credential with a freshly VERIFIED one, even after the old one expired.

        T-11 (FR-044): a restart offer brings a new permission, verified by the route. Unlike
        :meth:`refresh` this has no expiry guard -- the dial-time credential may already be dead when
        the restart arrives, and the new one is what revives the brain path. The subject check
        stays (INV-003): a credential for another identity never replaces this one. The SAME
        binding object is updated in place, because the pipeline's brain tools hold it.
        """
        if credential.subject != self._subject:
            raise IdentityMismatch(self._subject, credential.subject)
        self._credential = credential
        self.expiry_is_own = expiry_is_own

    def refresh_until(self, *, token: str, subject: str, deadline: float, now: float) -> None:
        """:meth:`refresh` with the new credential's expiry given as an absolute POSIX deadline.

        The client knows its token's expiry as a wall-clock instant (its ``exp`` claim), but this
        binding's clock is monotonic, and comparing the two directly made a refreshed credential
        effectively immortal: ``time.monotonic()`` counts from boot, so any POSIX deadline lies
        decades ahead of it. ``now`` is the wall-clock time the deadline is read against
        (``time.time()``); the remaining lifetime ``deadline - now`` is re-based onto this
        binding's clock — the same conversion ``permission.py`` applies to the dial-time
        credential. Raises exactly what :meth:`refresh` raises.
        """
        self.refresh(
            SessionCredential(
                token=token, subject=subject, expires_at=self._clock() + (deadline - now)
            )
        )
