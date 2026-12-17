"""Mint a LOCAL voice permission artifact, standing in for squoot_be's admission decision.

**LOCAL DEV ONLY.** In a real environment this artifact is minted by squoot_be after it makes
the admission decision (fleet capacity, per-caller limit) and signs it with the shared secret
in ``CONCIERGE_VOICE_PERMISSION_SECRET``. The local stack runs no squoot_be, so nothing would
ever mint one and every offer would 401 ``permission absent`` — this script fills that gap by
signing the same claim set with the same local secret.

It grants unconditionally: there is no capacity decision here, only the signature the voice
service checks. Never point this at a deployed environment.

Usage::

    uv run python scripts/mint_voice_permission.py --secret local-dev-voice-secret
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import jwt

from concierge.transport.permission import VOICE_ARTIFACT_AUDIENCE, VOICE_ARTIFACT_ISSUER


def mint(secret: str, subject: str, access_token: str, ttl_seconds: int) -> str:
    """Sign the claim set ``HmacPermissionVerifier.verify`` requires: sub, exp, act, aud, iss."""
    now = int(time.time())
    claims = {
        "sub": subject,
        "act": access_token,
        "aud": VOICE_ARTIFACT_AUDIENCE,
        "iss": VOICE_ARTIFACT_ISSUER,
        "iat": now,
        "exp": now + ttl_seconds,
    }
    return jwt.encode(claims, secret, algorithm="HS256")


def main() -> None:
    parser = argparse.ArgumentParser(description="Mint a local voice permission artifact.")
    parser.add_argument("--secret", required=True, help="CONCIERGE_VOICE_PERMISSION_SECRET value")
    parser.add_argument("--sub", default="local-dev-user", help="verified caller identity")
    parser.add_argument(
        "--access-token",
        default=None,
        help="bearer token the brain authenticates each turn with; defaults to an unsigned dev JWT",
    )
    # 30s matches the deployed TTL. Local ICE gathering on loopback is fast, but the artifact is
    # still minted last (after the offer is built), so a longer default only hides ordering bugs.
    parser.add_argument("--ttl", type=int, default=300, help="seconds until exp (default 300)")
    args = parser.parse_args()

    access_token = args.access_token
    if access_token is None:
        # scripts/ is not a package, so import the sibling by path rather than by name.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from mint_demo_jwt import StaffRole, build_claims
        from mint_demo_jwt import mint as mint_brain_jwt

        access_token = mint_brain_jwt(build_claims(args.sub, None, StaffRole.OWNER), None)

    print(mint(args.secret, args.sub, access_token, args.ttl))


if __name__ == "__main__":
    main()
