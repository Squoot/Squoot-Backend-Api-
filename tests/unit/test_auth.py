"""The authentication boundary: delegation tokens in, ``Principal`` out (B3, ADR-0013, INV-009).

Two distinct bugs are pinned here, both of which the service shipped with:

1. **Nothing verified a signature.** ``_decode_unverified`` base64-decoded the claims and trusted
   them, so any well-formed JWT with a ``sub`` granted that user's identity, history, and pending
   confirm-gate.
2. **The claim shape was wrong.** ``principal_from_claims`` read a top-level ``businesses[]``, but
   ``authtoken.RoleSet`` nests memberships under ``roles``. Against a real backend token every
   Principal came out with **zero memberships** — silent, and invisible while tools were stubbed.

The most important test in this file is
:func:`test_a_raw_backend_client_token_is_refused_even_under_a_shared_secret`: the concierge must
never accept the user's own token, because doing so is what the old pass-through did.
"""

from __future__ import annotations

import time
from typing import Any

import jwt
import pytest
from fastapi import HTTPException

from concierge.api.auth import (
    UnverifiedAuthInProductionError,
    principal_from_claims,
    refuse_unverified_auth_in_production,
    require_principal,
)
from concierge.api.verifier import (
    DelegationTokenVerifier,
    InvalidCredential,
    UnverifiedDevVerifier,
    get_verifier,
)
from concierge.config import get_settings
from concierge.tools.principal import PrincipalMode, StaffRole

SECRET = "s" * 32
OTHER_SECRET = "o" * 32
ISSUER = "squoot-be"
AUDIENCE = "squoot-concierge"


@pytest.fixture(autouse=True)
def _clear_caches():
    """Both singletons are ``lru_cache``d; a stale one would leak config across tests."""
    get_settings.cache_clear()
    get_verifier.cache_clear()
    yield
    get_settings.cache_clear()
    get_verifier.cache_clear()


def _claims(**overrides: Any) -> dict[str, Any]:
    """A well-formed delegation claim set, before any override."""
    now = int(time.time())
    claims: dict[str, Any] = {
        "sub": "user-1",
        "iss": ISSUER,
        "aud": AUDIENCE,
        "iat": now,
        "exp": now + 300,
        "jti": "jti-1",
        "act": {"sub": "squoot-be"},
        "roles": {"mode": "client", "is_client": True},
        "scopes": ["bookings:read"],
    }
    claims.update(overrides)
    return claims


def _token(secret: str = SECRET, **overrides: Any) -> str:
    return jwt.encode(_claims(**overrides), secret, algorithm="HS256")


def _verifier(*secrets: str) -> DelegationTokenVerifier:
    return DelegationTokenVerifier(secrets or (SECRET,), issuer=ISSUER, audience=AUDIENCE)


# --- The claim shape ------------------------------------------------------------------


def test_memberships_come_from_the_nested_roles_object() -> None:
    """The bug: memberships live under ``roles.businesses``, not at the top level."""
    claims = _claims(
        roles={
            "mode": "business",
            "is_client": True,
            "businesses": [{"business_id": "biz-1", "staff_role": int(StaffRole.ADMIN)}],
        }
    )

    principal = principal_from_claims(claims, "tok")

    assert principal.user_id == "user-1"
    assert principal.mode is PrincipalMode.BUSINESS
    assert [(m.business_id, m.staff_role) for m in principal.businesses] == [
        ("biz-1", StaffRole.ADMIN)
    ]
    assert principal.scopes == frozenset({"bookings:read"})


def test_a_top_level_businesses_claim_grants_nothing() -> None:
    """Locks the old shape out: reading it again would grant memberships nothing validated."""
    claims = _claims(
        businesses=[{"business_id": "biz-1", "staff_role": int(StaffRole.OWNER)}],
        roles={"mode": "business", "is_client": True},
    )

    assert principal_from_claims(claims, "tok").businesses == ()


def test_a_client_mode_token_carrying_memberships_has_them_dropped() -> None:
    """Defence in depth: the backend never mints this, so a token that does is not to be trusted.

    Honouring it would let a minting-side bug hand out business authority under a client-mode token
    — exactly the disclosure ``authtoken.RoleSet``'s own comment says the mode split prevents.
    """
    claims = _claims(
        roles={
            "mode": "client",
            "is_client": True,
            "businesses": [{"business_id": "biz-1", "staff_role": int(StaffRole.OWNER)}],
        }
    )

    principal = principal_from_claims(claims, "tok")

    assert principal.businesses == ()
    assert principal.mode is PrincipalMode.CLIENT


def test_an_unrecognised_staff_role_drops_the_membership_rather_than_defaulting() -> None:
    claims = _claims(
        roles={"mode": "business", "businesses": [{"business_id": "biz-1", "staff_role": 99}]}
    )

    assert principal_from_claims(claims, "tok").businesses == ()


def test_an_unknown_mode_falls_back_to_the_least_privileged_context() -> None:
    principal = principal_from_claims(_claims(roles={"mode": "superuser"}), "tok")

    assert principal.mode is PrincipalMode.CLIENT


def test_a_token_with_no_subject_is_refused() -> None:
    claims = _claims()
    del claims["sub"]

    with pytest.raises(InvalidCredential, match="subject"):
        principal_from_claims(claims, "tok")


# --- Signature verification -----------------------------------------------------------


def test_a_correctly_signed_token_verifies() -> None:
    assert _verifier().verify(_token())["sub"] == "user-1"


def test_a_token_signed_with_the_wrong_secret_is_refused() -> None:
    with pytest.raises(InvalidCredential, match="signature"):
        _verifier().verify(_token(OTHER_SECRET))


def test_an_unsigned_alg_none_token_is_refused() -> None:
    """The forgery the old boundary accepted. ``algorithms`` is pinned, so the header cannot pick."""
    forged = jwt.encode(_claims(), key="", algorithm="none")

    with pytest.raises(InvalidCredential):
        _verifier().verify(forged)


def test_an_expired_token_is_refused() -> None:
    now = int(time.time())
    with pytest.raises(InvalidCredential, match="expired"):
        _verifier().verify(_token(exp=now - 3600, iat=now - 7200))


def test_a_token_missing_an_expiry_entirely_is_refused() -> None:
    """Without an explicit requirement a missing ``exp`` is simply never checked — i.e. immortal."""
    claims = _claims()
    del claims["exp"]

    with pytest.raises(InvalidCredential):
        _verifier().verify(jwt.encode(claims, SECRET, algorithm="HS256"))


def test_a_token_from_another_issuer_is_refused() -> None:
    with pytest.raises(InvalidCredential):
        _verifier().verify(_token(iss="squoot-client"))


def test_a_token_for_another_audience_is_refused() -> None:
    with pytest.raises(InvalidCredential):
        _verifier().verify(_token(aud="squoot-admin"))


def test_a_signed_token_without_an_actor_claim_is_refused() -> None:
    """``act.sub`` is what marks a token as delegated rather than a direct grant."""
    claims = _claims()
    del claims["act"]

    with pytest.raises(InvalidCredential, match="delegation"):
        _verifier().verify(jwt.encode(claims, SECRET, algorithm="HS256"))


def test_a_raw_backend_client_token_is_refused_even_under_a_shared_secret() -> None:
    """INV-009: the user's own token is never a credential here — the pass-through path is closed.

    Signed with the concierge's *own* secret on purpose. That is the worst case (someone wires the
    same secret into both services), and it still fails: a squoot_be client token carries
    ``iss=squoot-client``, no ``aud`` at all, and no ``act``. Any one of those is fatal.
    """
    now = int(time.time())
    client_token = jwt.encode(
        {
            "uid": "user-1",
            "sub": "user-1",
            "typ": "access",
            "iss": "squoot-client",
            "iat": now,
            "exp": now + 900,
            "jti": "abc",
            "sid": "session-1",
            "roles": {"mode": "business", "is_client": True, "businesses": []},
        },
        SECRET,
        algorithm="HS256",
    )

    with pytest.raises(InvalidCredential):
        _verifier().verify(client_token)


# --- Secret rotation ------------------------------------------------------------------


def test_a_token_signed_with_the_previous_secret_still_verifies_during_rotation() -> None:
    """A rotation must not drop live sessions mid-call."""
    verifier = _verifier(SECRET, OTHER_SECRET)

    assert verifier.verify(_token(OTHER_SECRET))["sub"] == "user-1"


def test_expiry_is_reported_even_when_a_later_secret_would_also_be_tried() -> None:
    """Claim failures do not depend on the secret, so they must not be masked as signature errors."""
    now = int(time.time())
    verifier = _verifier(SECRET, OTHER_SECRET)

    with pytest.raises(InvalidCredential, match="expired"):
        verifier.verify(_token(SECRET, exp=now - 3600, iat=now - 7200))


def test_a_verifier_refuses_a_secret_shorter_than_the_backend_minimum() -> None:
    """Fails when the verifier is built (startup), not on the first 401 in production."""
    with pytest.raises(ValueError, match="at least 32 bytes"):
        DelegationTokenVerifier(["too-short"], issuer=ISSUER, audience=AUDIENCE)


def test_a_verifier_with_no_secret_at_all_is_a_construction_error() -> None:
    with pytest.raises(ValueError, match="at least one signing secret"):
        DelegationTokenVerifier([], issuer=ISSUER, audience=AUDIENCE)


# --- Verifier selection and the startup guard -----------------------------------------


def test_configuring_a_secret_selects_the_real_verifier(monkeypatch) -> None:
    monkeypatch.setenv("CONCIERGE_DELEGATION_TOKEN_SECRET", SECRET)
    get_settings.cache_clear()
    get_verifier.cache_clear()

    verifier = get_verifier()

    assert isinstance(verifier, DelegationTokenVerifier)
    assert verifier.verifies_signatures


def test_no_secret_selects_the_dev_verifier(monkeypatch) -> None:
    monkeypatch.delenv("CONCIERGE_DELEGATION_TOKEN_SECRET", raising=False)
    get_settings.cache_clear()
    get_verifier.cache_clear()

    assert isinstance(get_verifier(), UnverifiedDevVerifier)


def test_production_refuses_to_start_without_signature_verification(monkeypatch) -> None:
    """The guard now asks the verifier, not the environment name."""
    monkeypatch.setenv("CONCIERGE_ENV", "production")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "us.anthropic.claude-x")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_DEEP", "us.anthropic.claude-x")
    monkeypatch.setenv("CONCIERGE_REDIS_URL", "redis://x:6379")
    monkeypatch.delenv("CONCIERGE_DELEGATION_TOKEN_SECRET", raising=False)
    get_settings.cache_clear()
    get_verifier.cache_clear()

    with pytest.raises(UnverifiedAuthInProductionError, match="refusing to start"):
        refuse_unverified_auth_in_production()


def test_production_starts_once_a_real_verifier_is_configured(monkeypatch) -> None:
    monkeypatch.setenv("CONCIERGE_ENV", "production")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "us.anthropic.claude-x")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_DEEP", "us.anthropic.claude-x")
    monkeypatch.setenv("CONCIERGE_REDIS_URL", "redis://x:6379")
    monkeypatch.setenv("CONCIERGE_DELEGATION_TOKEN_SECRET", SECRET)
    get_settings.cache_clear()
    get_verifier.cache_clear()

    refuse_unverified_auth_in_production()  # must not raise


# --- The FastAPI dependency -----------------------------------------------------------


@pytest.mark.asyncio
async def test_require_principal_builds_the_principal_from_a_verified_token(monkeypatch) -> None:
    monkeypatch.setenv("CONCIERGE_DELEGATION_TOKEN_SECRET", SECRET)
    get_settings.cache_clear()
    get_verifier.cache_clear()

    principal = await require_principal(f"Bearer {_token()}")

    assert principal.user_id == "user-1"
    assert principal.access_token is not None


@pytest.mark.asyncio
async def test_require_principal_401s_a_forged_token_once_verification_is_on(monkeypatch) -> None:
    """End to end: the demo forgery that works in dev must stop working when a secret is set."""
    monkeypatch.setenv("CONCIERGE_DELEGATION_TOKEN_SECRET", SECRET)
    get_settings.cache_clear()
    get_verifier.cache_clear()

    with pytest.raises(HTTPException) as caught:
        await require_principal(f"Bearer {_token(OTHER_SECRET)}")

    assert caught.value.status_code == 401


@pytest.mark.asyncio
async def test_require_principal_401s_a_missing_credential() -> None:
    with pytest.raises(HTTPException) as caught:
        await require_principal(None)

    assert caught.value.status_code == 401
