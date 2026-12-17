"""Turn a bearer token into a trusted claim set — the service's one authentication boundary.

The concierge sits **behind** squoot_be (ADR-0013): the app never reaches it directly. What arrives
here is therefore not the user's own client token but a short-lived *delegation* token the backend
mints after authenticating the user itself.

That distinction is the whole security design, so it is worth stating plainly. squoot_be signs
client tokens with **symmetric HS256 secrets** (``squoot_be/internal/platform/authtoken``) — there is
no JWKS and no public key, which is why this module does not do what ``auth.py`` used to promise.
Verifying a *user's* token would require giving the concierge the backend's client access secret,
and an HMAC secret verifies and **mints** with equal ease: a container compromise would forge any
user's token platform-wide. That is precisely what INV-009 forbids, so the concierge is never given
that key. It holds a separate secret that is useless outside its own audience.

A raw squoot_be client token consequently fails here for four independent reasons — wrong secret,
``iss=squoot-client``, no ``aud`` claim at all, and no ``act`` — which is the property
:func:`~concierge.api.auth.require_principal`'s tests pin down.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Protocol

import jwt

from concierge.config import get_settings

logger = logging.getLogger(__name__)

__all__ = [
    "DelegationTokenVerifier",
    "InvalidCredential",
    "TokenVerifier",
    "UnverifiedDevVerifier",
    "get_verifier",
    "read_claims_unverified",
]

MIN_SECRET_BYTES = 32
"""Shortest signing secret accepted, mirroring ``authtoken.minSecretLen`` on the Go side.

Enforced when the verifier is constructed rather than at first request, so a deployment carrying a
too-short secret fails at startup instead of 401-ing every caller once traffic arrives.
"""

_REQUIRED_CLAIMS = ["exp", "iss", "aud", "sub"]
"""Claims whose *absence* is rejected outright.

PyJWT validates a claim it is given but says nothing about one that was never present, so without
this a token omitting ``exp`` would simply never expire.
"""


class InvalidCredential(Exception):
    """The bearer token could not be turned into a principal.

    Deliberately carries no detail about *which* check failed beyond a short reason: the caller is
    told 401, not handed an oracle for probing the token format.
    """


def _b64url_decode(segment: str) -> bytes:
    """Decode a JWT segment, restoring the padding JWTs strip."""
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def read_claims_unverified(token: str) -> dict[str, Any]:
    """Read a JWT's claims WITHOUT verifying anything. **Not an authentication boundary.**

    This exists for exactly one caller — ``transport/runner.py``, which needs a stable opaque key to
    compare a session's first credential against a later refresh (INV-003). It is deliberately not
    an authorization decision there, and it must never become one anywhere else: nothing may be
    granted, denied, or scoped on what this returns. Authentication is
    :meth:`TokenVerifier.verify`, and the brain performs it on every single turn regardless of what
    the transport read here.

    :class:`UnverifiedDevVerifier` also builds on it, which is why that verifier reports
    ``verifies_signatures = False`` and why the process refuses to serve with it outside dev.
    """
    parts = token.split(".")
    if len(parts) != 3:
        raise InvalidCredential("malformed token")
    try:
        claims = json.loads(_b64url_decode(parts[1]))
    except (ValueError, binascii.Error) as exc:
        raise InvalidCredential("unreadable token claims") from exc
    if not isinstance(claims, dict):
        raise InvalidCredential("unexpected token claims")
    return claims


class TokenVerifier(Protocol):
    """The seam between "a string arrived" and "these claims are trustworthy".

    Mirrors the ``BookingBackend`` protocol's shape on purpose: one real implementation, one dev
    implementation, and a single property the startup guard can interrogate so "is this deployment
    actually verifying anything?" is a question with a machine-checkable answer rather than an
    inference from ``CONCIERGE_ENV``.
    """

    @property
    def verifies_signatures(self) -> bool:
        """Whether this verifier is a real security boundary. ``False`` bars production startup."""
        ...

    def verify(self, token: str) -> dict[str, Any]:
        """Return the token's claims, or raise :class:`InvalidCredential`."""
        ...


class DelegationTokenVerifier:
    """Verifies a backend-minted delegation token (ADR-0013). HS256, pinned issuer and audience.

    ``algorithms`` is pinned to a single entry rather than left to the token's own header — the
    header is attacker-controlled, and honouring it is how ``alg: none`` and RS256/HMAC confusion
    attacks work. ``act.sub`` is then required on top of a valid signature: it is the claim that
    distinguishes "squoot-be minted this on a user's behalf" from any other token that might one day
    be signed with the same secret, and it is what keeps the old raw-token pass-through closed.
    """

    def __init__(
        self,
        secrets: Sequence[str],
        *,
        issuer: str,
        audience: str,
        leeway_seconds: float = 30.0,
    ) -> None:
        usable = [secret for secret in secrets if secret]
        if not usable:
            raise ValueError("a delegation token verifier needs at least one signing secret")
        too_short = [len(s) for s in usable if len(s.encode("utf-8")) < MIN_SECRET_BYTES]
        if too_short:
            raise ValueError(
                f"delegation signing secrets must be at least {MIN_SECRET_BYTES} bytes "
                f"(got {sorted(too_short)}) — matches the backend's own minimum"
            )
        self._secrets = tuple(usable)
        self._issuer = issuer
        self._audience = audience
        self._leeway = leeway_seconds

    @property
    def verifies_signatures(self) -> bool:
        return True

    def verify(self, token: str) -> dict[str, Any]:
        claims = self._decode_with_any_secret(token)
        actor = claims.get("act")
        actor_sub = actor.get("sub") if isinstance(actor, dict) else None
        if not isinstance(actor_sub, str) or not actor_sub:
            # A correctly-signed token that nobody delegated. Refused rather than accepted as a
            # direct grant: the concierge only ever acts on a user's behalf, never as itself.
            raise InvalidCredential("token is not a delegation token")
        return claims

    def _decode_with_any_secret(self, token: str) -> dict[str, Any]:
        """Try each configured secret so a rotation can overlap without dropping live sessions.

        Only a *signature* failure moves on to the next secret. Expiry, issuer, and audience do not
        depend on which secret signed the token, so re-checking them against every secret in turn
        would report a misleading reason for the refusal and do needless HMAC work.
        """
        last_signature_error: jwt.InvalidTokenError | None = None
        for secret in self._secrets:
            try:
                decoded: dict[str, Any] = jwt.decode(
                    token,
                    secret,
                    algorithms=["HS256"],
                    issuer=self._issuer,
                    audience=self._audience,
                    leeway=self._leeway,
                    options={"require": _REQUIRED_CLAIMS},
                )
            except jwt.InvalidSignatureError as exc:
                last_signature_error = exc
                continue
            except jwt.ExpiredSignatureError as exc:
                raise InvalidCredential("token expired") from exc
            except jwt.InvalidTokenError as exc:
                raise InvalidCredential("token rejected") from exc
            return decoded
        raise InvalidCredential("bad token signature") from last_signature_error


class UnverifiedDevVerifier:
    """Reads claims without verifying anything — local development only.

    Kept so the P1 scaffold, ``scripts/mint_demo_jwt.py``, and the test suite work with no shared
    secret configured. :func:`~concierge.api.auth.refuse_unverified_auth_in_production` refuses to
    let the process serve traffic with this in place outside dev/test.
    """

    @property
    def verifies_signatures(self) -> bool:
        return False

    def verify(self, token: str) -> dict[str, Any]:
        return read_claims_unverified(token)


@lru_cache
def get_verifier() -> TokenVerifier:
    """The process-wide verifier: real when a delegation secret is configured, dev otherwise.

    Selecting on *configuration* rather than on ``CONCIERGE_ENV`` is the point. It means a staging
    box with a secret really verifies, and a production box without one cannot quietly fall back to
    trusting whatever it is handed — it fails to start instead.
    """
    settings = get_settings()
    secrets = settings.delegation_token_secrets
    if not secrets:
        return UnverifiedDevVerifier()
    return DelegationTokenVerifier(
        secrets,
        issuer=settings.delegation_token_issuer,
        audience=settings.delegation_token_audience,
        leeway_seconds=settings.delegation_token_leeway_seconds,
    )
