"""Mint a dev token for local ``/v1/chat`` testing — signed, or deliberately forged.

Two modes, because there are two things worth testing locally:

``--secret <s>``
    Mints a **real** delegation token of the shape squoot_be will produce (ADR-0013): HS256,
    ``iss=squoot-be``, ``aud=squoot-concierge``, ``act.sub=squoot-be``, nested ``roles``. Point it
    at a process configured with the same ``CONCIERGE_DELEGATION_TOKEN_SECRET`` and the request
    succeeds. This is how you exercise the verifier before the Go side exists.

no ``--secret``
    Mints an **unsigned** ``alg: none`` token. Against a configured process this must 401 — that is
    the point of minting it. It is accepted only by the dev verifier, which the service refuses to
    start with outside dev/test.

Usage::

    uv run python scripts/mint_demo_jwt.py
    uv run python scripts/mint_demo_jwt.py --sub alice --business-id biz_salon_1 --role OWNER
    uv run python scripts/mint_demo_jwt.py --secret "$CONCIERGE_DELEGATION_TOKEN_SECRET"
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import time
from enum import IntEnum
from typing import Any

DEFAULT_ISSUER = "squoot-be"
DEFAULT_AUDIENCE = "squoot-concierge"
DEFAULT_TTL_SECONDS = 300

DEFAULT_SCOPES = ("availability:read", "bookings:read", "bookings:write", "waitlist:write")
"""The full ADR-0008 scope set, so a demo token can drive every tool the concierge exposes."""


class StaffRole(IntEnum):
    """Mirrors ``concierge.tools.principal.StaffRole`` (lower is more privileged)."""

    OWNER = 1
    MANAGER = 2
    STAFF = 3
    RECEPTIONIST = 4


def _b64url(data: bytes) -> str:
    """Base64url-encode without padding, as JWT segments require."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def build_claims(
    sub: str,
    business_id: str | None,
    role: StaffRole,
    *,
    issuer: str = DEFAULT_ISSUER,
    audience: str = DEFAULT_AUDIENCE,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    now: int | None = None,
) -> dict[str, Any]:
    """Build the delegation claim set ``principal_from_claims`` expects.

    Memberships go under ``roles.businesses`` — the nested shape ``authtoken.RoleSet`` uses. A
    top-level ``businesses`` list is ignored by the service on purpose, so minting one here would
    produce a token that looks right and grants nothing.
    """
    issued_at = int(time.time()) if now is None else now
    mode = "business" if business_id is not None else "client"
    roles: dict[str, Any] = {"mode": mode, "is_client": True}
    if business_id is not None:
        roles["businesses"] = [{"business_id": business_id, "staff_role": int(role)}]
    return {
        "sub": sub,
        "uid": sub,
        "iss": issuer,
        "aud": audience,
        "iat": issued_at,
        "exp": issued_at + ttl_seconds,
        "jti": f"demo-{issued_at}",
        "sid": f"demo-session-{sub}",
        # The actor claim (RFC 8693): squoot_be acting on the user's behalf. Its absence is what
        # makes a raw user token fail even if it somehow carried the right signature.
        "act": {"sub": issuer},
        "roles": roles,
        "scopes": list(DEFAULT_SCOPES),
    }


def mint(claims: dict[str, Any], secret: str | None) -> str:
    """Sign the claims with HS256, or emit an unsigned ``alg: none`` token when no secret is given."""
    if secret is None:
        header = {"alg": "none", "typ": "JWT"}
        return f"{_b64url(json.dumps(header).encode())}.{_b64url(json.dumps(claims).encode())}."

    header = {"alg": "HS256", "typ": "JWT"}
    signing_input = f"{_b64url(json.dumps(header).encode())}.{_b64url(json.dumps(claims).encode())}"
    signature = hmac.new(
        secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256
    ).digest()
    return f"{signing_input}.{_b64url(signature)}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Mint a dev token for local /v1/chat testing. With --secret it is a real delegation "
            "token; without one it is an unsigned forgery that a configured process must reject."
        )
    )
    parser.add_argument("--sub", default="demo-user", help="user id (JWT 'sub' claim)")
    parser.add_argument(
        "--business-id",
        default=None,
        help="business id for a business-mode token; omit for a pure client-mode caller",
    )
    parser.add_argument(
        "--role",
        default=StaffRole.OWNER.name,
        choices=[r.name for r in StaffRole],
        help="staff role for --business-id (default: %(default)s)",
    )
    parser.add_argument(
        "--secret",
        default=None,
        help="delegation signing secret; omit to mint an unsigned alg:none token instead",
    )
    parser.add_argument("--issuer", default=DEFAULT_ISSUER, help="'iss' claim")
    parser.add_argument("--audience", default=DEFAULT_AUDIENCE, help="'aud' claim")
    parser.add_argument("--ttl", type=int, default=DEFAULT_TTL_SECONDS, help="lifetime in seconds")
    args = parser.parse_args()

    claims = build_claims(
        args.sub,
        args.business_id,
        StaffRole[args.role],
        issuer=args.issuer,
        audience=args.audience,
        ttl_seconds=args.ttl,
    )
    print(mint(claims, args.secret))


if __name__ == "__main__":
    main()
