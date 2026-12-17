"""Resolve the verified ``Principal`` from the request credential (FR-010).

This is the ONLY place identity enters the service. Everything downstream — graph, tools,
capabilities — consumes the resolved ``Principal``, never the raw request.

The credential is a short-lived **delegation token** minted by squoot_be after it has authenticated
the user itself (ADR-0013); the concierge is an internal service with no public front door. Why it
is not the user's own token, and why there is no JWKS to verify against, is explained in
:mod:`concierge.api.verifier` — that module owns the trust decision, this one owns turning a trusted
claim set into a ``Principal``.

Whether verification is real depends on configuration, not on ``CONCIERGE_ENV``: with no delegation
secret configured the dev verifier is selected, and :func:`refuse_unverified_auth_in_production`
stops the process from serving traffic that way outside dev/test.
"""

from __future__ import annotations

import logging
from typing import Annotated, Any

from fastapi import Depends, Header, HTTPException, status

from concierge.api.verifier import InvalidCredential, TokenVerifier, get_verifier
from concierge.config import get_settings
from concierge.tools.principal import BusinessMembership, Principal, PrincipalMode, StaffRole

logger = logging.getLogger(__name__)

__all__ = [
    "CurrentPrincipal",
    "InvalidCredential",
    "UnverifiedAuthInProductionError",
    "principal_from_claims",
    "refuse_unverified_auth_in_production",
    "require_principal",
]


class UnverifiedAuthInProductionError(Exception):
    """The process refuses to start: unverified-JWT auth must never run in a real environment."""


def refuse_unverified_auth_in_production(verifier: TokenVerifier | None = None) -> None:
    """Fail fast at startup rather than silently serving unverified auth in prod (FR-080 spirit).

    Call once, before accepting traffic (``lifespan``, not per-request) — a per-request check would
    still let a misconfigured deployment serve real bookings under a forged ``sub`` claim for
    however long it takes someone to notice.

    The guard interrogates the **verifier**, not the environment name. Asking "is this deployment
    actually checking signatures?" is the property that matters; ``CONCIERGE_ENV`` was only ever a
    proxy for it, and a proxy that says nothing about whether a secret was configured.
    """
    settings = get_settings()
    verifier = verifier if verifier is not None else get_verifier()
    if settings.is_production_like and not verifier.verifies_signatures:
        raise UnverifiedAuthInProductionError(
            f"refusing to start with env={settings.env!r}: no delegation signing secret is "
            "configured, so /v1/chat would accept any well-formed JWT without verifying its "
            "signature. Set CONCIERGE_DELEGATION_TOKEN_SECRET to the value shared with squoot_be "
            "(ADR-0013)."
        )


def _memberships(entries: Any) -> list[BusinessMembership]:
    """Parse ``roles.businesses[]`` into memberships, dropping anything not fully understood."""
    memberships: list[BusinessMembership] = []
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        business_id = entry.get("business_id") or entry.get("id")
        raw_role: Any = entry.get("staff_role") or entry.get("role")
        if not isinstance(business_id, str):
            continue
        try:
            role = StaffRole(int(raw_role))
        except (TypeError, ValueError):
            # An unknown role is not a "some access" default — drop the membership.
            logger.warning("dropping membership with unrecognised role %r", raw_role)
            continue
        memberships.append(BusinessMembership(business_id=business_id, staff_role=role))
    return memberships


def _mode(raw: Any) -> PrincipalMode:
    """Parse ``roles.mode``, falling back to the least-privileged context.

    An unknown or absent mode does not fail the request — the memberships are what actually gate
    anything, and they are parsed independently. Defaulting to ``CLIENT`` means the fallback can
    only ever narrow authority.
    """
    if not isinstance(raw, str):
        return PrincipalMode.CLIENT
    try:
        return PrincipalMode(raw)
    except ValueError:
        logger.warning("unrecognised token mode %r; treating as client", raw)
        return PrincipalMode.CLIENT


def _scopes(raw: Any) -> frozenset[str]:
    """Parse ``scopes[]``, keeping only non-empty strings (ADR-0008 attenuation)."""
    if not isinstance(raw, list):
        return frozenset()
    return frozenset(scope for scope in raw if isinstance(scope, str) and scope)


def principal_from_claims(claims: dict[str, Any], access_token: str) -> Principal:
    """Build the Principal from a verified claim set.

    Memberships live under ``roles.businesses[]``, matching ``authtoken.RoleSet`` on the Go side —
    a **nested** object, not a top-level ``businesses[]``. Reading the top-level key (as this
    function used to) silently produced a principal with zero memberships against every real token,
    which fails closed but would have made every business-mode capability quietly unavailable.

    Client-mode memberships are then dropped even if present. The backend already guarantees a
    client-mode token carries none; re-checking it here means a bug or a hand-rolled token on the
    minting side cannot widen authority, and costs one comparison.
    """
    user_id = claims.get("sub") or claims.get("uid")
    if not isinstance(user_id, str) or not user_id:
        raise InvalidCredential("token has no subject")

    if claims.get("businesses"):
        # Not merged in — that shape is not what the backend mints, and quietly accepting it would
        # let a differently-shaped token grant memberships the nested path never validated.
        logger.warning("ignoring top-level 'businesses' claim; memberships live under 'roles'")

    roles = claims.get("roles")
    roles = roles if isinstance(roles, dict) else {}

    mode = _mode(roles.get("mode"))
    memberships = _memberships(roles.get("businesses"))
    if mode is PrincipalMode.CLIENT and memberships:
        logger.warning("dropping %d membership(s) from a client-mode token", len(memberships))
        memberships = []

    return Principal(
        user_id=user_id,
        businesses=tuple(memberships),
        access_token=access_token,
        display_name=_display_name(claims),
        mode=mode,
        scopes=_scopes(claims.get("scopes")),
    )


# Claims a given name might arrive under, most specific first. `squoot_be`'s own client JWT
# (authtoken.Claims: uid/typ/roles/sid) carries NONE of these today — the user's `first_name` lives
# on the user record and the signup response, not in the token — so in practice this resolves to
# None and the concierge greets the caller without a name. The lookup exists so that adding a claim
# backend-side is a one-line change there rather than a change here, and `given_name`/`name` are
# the standard OIDC spellings it would most likely use.
_NAME_CLAIMS = ("given_name", "first_name", "name", "preferred_username")


def _display_name(claims: dict[str, Any]) -> str | None:
    """The caller's given name from the token, or None — which is the normal case.

    Takes only the FIRST word of a full name: "Radik Mustafin" is addressed as "Radik". Anything
    that is not a non-empty string is ignored rather than coerced, so a malformed claim degrades to
    a nameless greeting instead of the concierge saying "Hi None".
    """
    for claim in _NAME_CLAIMS:
        value = claims.get(claim)
        if isinstance(value, str) and value.strip():
            return value.strip().split()[0]
    return None


async def require_principal(
    authorization: Annotated[str | None, Header()] = None,
) -> Principal:
    """FastAPI dependency: the verified caller, or 401. Fails closed (FR-012)."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="missing bearer credential",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = authorization.split(" ", 1)[1].strip()
    try:
        return principal_from_claims(get_verifier().verify(token), token)
    except InvalidCredential as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


CurrentPrincipal = Annotated[Principal, Depends(require_principal)]
