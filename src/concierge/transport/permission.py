"""Verify the voice permission artifact `squoot_be` mints (voice-concurrency-control #23).

Under delegated admission, `squoot_be` decides whether a caller may open a voice session — fleet
capacity, per-caller limits — and hands the client a short-lived, single-use artifact (A4) that says
"this identity was granted permission, once, just now". This module is the ONE place that artifact
is checked before a session is allowed to start.

**The critical distinction (INV-003):** this module VERIFIES a signature against a known key and
BINDS the identity the artifact carries. It never authenticates a caller (it has no notion of
passwords, sessions, or login) and never authorizes anything (it has no notion of roles, scopes, or
what the caller may do — that stays `squoot_be`'s job, decided before the artifact was even minted).
A signature check is not an authorization decision; nothing here branches on who the caller is.

Replaces `runner.py`'s old `_opaque_subject`/`_session_credential`, which read the app's own bearer
token WITHOUT verifying its signature and deferred all authentication to the brain. That shape does
not hold under delegated admission: admission already happened, server-side, before the dial, so the
voice service must be able to trust the identity itself, for the session's whole life (INV-002) —
not merely forward an opaque string the brain might reject three turns later.

Format (recorded here and in `_spec/features/voice-concurrency-control/references.md`, ## API
contract):

- A **JWT**, HS256-signed with a key shared between `squoot_be` and this service (out-of-band —
  Secrets Manager, matching every other cross-service secret in this platform). Symmetric because
  `squoot_be` and this service are both first-party and already share config the same way
  (`docs/DEPLOYMENT.md`); nothing here is a public/third-party consumer that would want asymmetric
  verification. Swapping to RS256/JWKS later is a verifier-construction change, not a call-site
  change — every call site depends on :class:`PermissionVerifier`, never on HS256 specifically.
- Claims: ``sub`` (the verified identity, opaque string — mirrors `squoot_be`'s existing
  ``tenancy.Caller``/`authtoken.Claims` subject), ``exp`` (POSIX seconds — short-lived per A4:
  seconds, not minutes, since its only job is to authorize the one dial immediately following
  grant), ``iat``, ``aud`` fixed to ``"voice"`` (so a general API bearer token — or any other
  first-party JWT — can never be replayed here as a permission artifact; a token minted for one
  audience must not verify for another), ``iss`` fixed to ``"squoot_be"``, and ``act`` (the bearer
  access token the brain should keep authenticating every turn against — voice keeps calling the
  SAME `/v1/chat` contract text does, so this artifact is *admission* permission, not a replacement
  for the brain's own per-turn auth; ``act`` is what flows into `VoiceCredentialBinding` as
  `SessionCredential.token`).
- Single-use (A4): enforcing that at GRANT time is a `squoot_be`-side concern (the grant endpoint
  issues one artifact per admission decision and the release endpoint is separate) — this module
  has no store to check a `jti` against, and deliberately does not try to be one: an unbounded
  "seen artifacts" set here would be exactly the kind of accumulating structure this feature's
  Definition of Done forbids. The verified ``jti`` is READ and handed on (``VoicePermissionArtifact.
  jti``); what a restart offer's ``jti`` is compared with is the set of ``jti``s ONE live call has
  already accepted (``runner.py``), which ends with that call — never a process-wide store.

Verification is PLUGGABLE (:class:`PermissionVerifier`) precisely because `squoot_be`'s
`internal/voice` module does not exist yet (cross-repo blocker, this sub-issue's notes): production
wiring swaps in whatever key source lands (a static shared secret today, JWKS later) without
changing anything that calls `verify`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

import jwt

logger = logging.getLogger(__name__)

__all__ = [
    "HmacPermissionVerifier",
    "PermissionRejected",
    "PermissionRejectionReason",
    "PermissionVerifier",
    "VOICE_ARTIFACT_AUDIENCE",
    "VOICE_ARTIFACT_ISSUER",
    "VoicePermissionArtifact",
]

VOICE_ARTIFACT_AUDIENCE = "voice"
"""Fixed ``aud`` claim (FR-010): a token minted for any other audience must not verify here, so a
caller cannot replay their general API bearer token (or any other first-party JWT) as a voice
permission artifact."""

VOICE_ARTIFACT_ISSUER = "squoot_be"
"""Fixed ``iss`` claim — this artifact is only ever minted by the backend's admission decision."""


class PermissionRejectionReason(StrEnum):
    """Why an offer's permission artifact was refused (FR-010's four required categories)."""

    ABSENT = "absent"
    """No artifact was presented at all (TC-001, TC-011)."""

    MALFORMED = "malformed"
    """Present but not a well-formed JWT, or missing/wrong-shaped required claims (TC-011)."""

    EXPIRED = "expired"
    """Well-formed and correctly signed, but past its ``exp`` (TC-011)."""

    SIGNATURE_INVALID = "signature_invalid"
    """Well-formed, but the signature does not verify against the known key (TC-011)."""


class PermissionRejected(Exception):
    """The offer's permission artifact was refused — carries the specific reason so the caller
    (``runner.py``) can record it (FR-010: "MUST record the rejection")."""

    def __init__(self, reason: PermissionRejectionReason) -> None:
        self.reason = reason
        super().__init__(f"voice permission artifact rejected: {reason.value}")


@dataclass(frozen=True, slots=True)
class VoicePermissionArtifact:
    """One verified permission grant — everything a session needs to bind identity (INV-002) and
    keep talking to the brain (`access_token`), and nothing else.

    Deliberately NOT a :class:`~concierge.tools.principal.Principal`: this module verifies a
    signature and reads two claims. It has no roles, no business memberships, no notion of what the
    subject may do — building a ``Principal`` here would be exactly the authorization logic
    INV-003/INV-009 forbid the voice stage from ever holding.
    """

    subject: str
    """The verified identity permission was granted for (FR-009). Bound to the session for its
    whole life — see `runner.py`'s construction of `VoiceCredentialBinding` from this value."""

    access_token: str
    """The bearer token the brain should keep authenticating every turn against (``act`` claim) —
    unchanged from today's per-turn brain auth; this artifact only replaces how the VOICE SERVICE
    decides to start the session, not how the brain decides to answer a turn."""

    expires_at: float
    """Monotonic-scale deadline for the SESSION, on the SAME clock scale
    `SessionCredential.expires_at` uses, so it threads into `VoiceCredentialBinding` directly.

    Derived from the ``act`` token's own POSIX ``exp`` — the credential the brain keeps
    authenticating — NOT from the artifact's, which is only the ~30s admission window and would cap
    every call at half a minute. Falls back to the artifact's ``exp`` when ``act`` carries no usable
    expiry, so a malformed credential fails closed. See :meth:`PermissionVerifier.verify`."""

    session_id: str | None = None
    """``squoot_be``'s own id for the lease this grant reserved (``sid`` claim) — the key its
    ``POST /v1/voice/sessions/{session_id}/end`` releases on. Reported back verbatim at session end
    (``runner.py`` → ``capacity.py``). ``None`` when the backend predates the claim: the release
    then falls back to the pipecat connection id, which the backend never saw — observed on dev
    2026-08-20 as a 404 on every hangup, every lease held to its 960 s TTL, and a reused account
    locked out by the per-caller limit for that long."""

    jti: str | None = None
    """The verified ``jti`` claim — the grant's unique id. ``None`` when the artifact carries none.
    A live call remembers the ``jti``s it accepted on restarts and refuses a repeat (``runner.py``);
    this module only reads it, it keeps no store (see the module docstring)."""

    expiry_is_credentials_own: bool = True
    """True when :attr:`expires_at` came from the ``act`` token's own ``exp``; False when that
    token carried no usable expiry and the short admission window stood in for it (T-11). Only a
    credential's OWN expiry may end a call that is down in its grace window (EC-016): the fallback
    is a fail-closed bound on turns, not a statement that the credential died."""


class PermissionVerifier(Protocol):
    """Verifies a raw permission artifact and returns what a session needs to bind identity.

    A narrow protocol (mirrors `session.py`'s `MetricsSink`) so `runner.py` never depends on HS256,
    a shared secret, or any other detail of a specific key source — swapping the verification
    scheme later (JWKS, asymmetric keys) is a different implementation of this same protocol.
    """

    def verify(
        self, raw: str | None, *, now: float, monotonic_now: float
    ) -> VoicePermissionArtifact:
        """Verify ``raw`` and return the artifact it carries.

        ``raw is None`` (or empty) MUST raise :class:`PermissionRejected` with
        :attr:`PermissionRejectionReason.ABSENT` (TC-001) — every implementation handles this
        uniformly rather than each call site checking for `None` first, so "no artifact" is
        provably always a rejection and never an accidental bypass.

        ``now``/``monotonic_now`` mirror `runner.py`'s existing `_session_credential` convention:
        the artifact's own ``exp`` is POSIX seconds, but the returned deadline must be on the same
        monotonic scale the rest of the session's expiry machinery uses (`SessionCredential`,
        `VoiceCredentialBinding`) — mixing the two scales directly would make a session expire
        immediately or effectively never.
        """
        ...


class HmacPermissionVerifier:
    """Production-shape :class:`PermissionVerifier`: HS256 against one shared secret.

    Symmetric because `squoot_be` and this service are both first-party and already share
    configuration the same way every other cross-service secret in this platform does — nothing
    here is a public consumer that would motivate asymmetric verification. The secret arrives as a
    plain constructor argument (this module never imports `concierge.config`, matching every other
    `transport/` module's convention); the entrypoint (`runner.py::create_app`) reads it from
    `Settings` and wires it in.
    """

    def __init__(self, secret: str) -> None:
        self._secret = secret

    def verify(
        self, raw: str | None, *, now: float, monotonic_now: float
    ) -> VoicePermissionArtifact:
        if not raw:
            raise PermissionRejected(PermissionRejectionReason.ABSENT)

        try:
            claims: dict[str, Any] = jwt.decode(
                raw,
                self._secret,
                algorithms=["HS256"],
                audience=VOICE_ARTIFACT_AUDIENCE,
                issuer=VOICE_ARTIFACT_ISSUER,
                options={"require": ["sub", "exp", "act"], "verify_exp": False},
                # `verify_exp=False`: expiry is checked below against the INJECTED `now`, not
                # PyJWT's own `time.time()` read — every other clock in this codebase is injected
                # (`session.py`, `credentials.py`, the old `_session_credential`) so expiry tests
                # never need a real sleep or to race the wall clock; this keeps that discipline
                # rather than quietly reintroducing an un-injectable clock read here.
            )
        except jwt.InvalidSignatureError as exc:
            raise PermissionRejected(PermissionRejectionReason.SIGNATURE_INVALID) from exc
        except jwt.PyJWTError as exc:
            # Wrong algorithm, wrong audience/issuer, missing claims, unparseable token, etc. —
            # every one of these is "not a valid artifact", not specifically a bad signature or an
            # expiry (TC-011 requires all four categories be reachable, but a token that isn't even
            # shaped like ours is malformed, not "expired" or "forged").
            raise PermissionRejected(PermissionRejectionReason.MALFORMED) from exc

        subject = claims.get("sub")
        access_token = claims.get("act")
        exp = claims.get("exp")
        sid = claims.get("sid")
        session_id = sid if isinstance(sid, str) and sid else None
        raw_jti = claims.get("jti")
        jti = raw_jti if isinstance(raw_jti, str) and raw_jti else None
        if (
            not isinstance(subject, str)
            or not subject
            or not isinstance(access_token, str)
            or not access_token
            or not isinstance(exp, int | float)
            or isinstance(exp, bool)
        ):
            raise PermissionRejected(PermissionRejectionReason.MALFORMED)

        # Expiry, checked against the INJECTED `now` (see the `verify_exp=False` note above) —
        # inclusive: an artifact presented exactly at its deadline is already dead (A4: this
        # artifact's whole job is authorizing ONE dial immediately after grant, so there is no
        # reason to round in the caller's favour at the boundary).
        if float(exp) <= now:
            raise PermissionRejected(PermissionRejectionReason.EXPIRED)

        # The artifact's `exp` is the ADMISSION window and nothing more. `squoot_be` mints it 30s
        # long on purpose (`internal/voice/permission.go`: DefaultArtifactTTL) because its only job
        # is authorizing the ONE dial that follows the grant — the check just above is where that
        # window does its work.
        #
        # The SESSION, though, lives as long as the credential it will keep presenting to the brain:
        # the `act` bearer token, which `JWT_ACCESS_TTL` gives 15 minutes by default. Deriving the
        # session deadline from the artifact instead capped every call at ~30s and ended it
        # mid-conversation with CredentialExpired's "session has timed out for security" notice —
        # measured live against dev 2026-08-20: session started 07:40:11, refused 07:40:48.
        #
        # `act` is opaque to this service and deliberately NOT verified here: it is the brain's
        # credential, and the brain authenticates it on every turn (INV-003 — this module verifies a
        # signature and reads claims; it makes no authorization decision). Reading `exp` without
        # verifying only sets a LOCAL deadline, so a forged value cannot widen access — the brain
        # still rejects the token itself. If `act` is unreadable, carries no usable `exp`, or is
        # already past, fall back to the artifact's own expiry: a malformed credential must fail
        # closed to the short window, never grant an unbounded session.
        session_deadline: float | None = None
        try:
            act_claims: dict[str, Any] = jwt.decode(
                access_token, options={"verify_signature": False}
            )
        except jwt.PyJWTError:
            act_claims = {}
        act_exp = act_claims.get("exp")
        if (
            isinstance(act_exp, int | float)
            and not isinstance(act_exp, bool)
            and float(act_exp) > now
        ):
            session_deadline = float(act_exp)

        deadline = session_deadline if session_deadline is not None else float(exp)
        # Re-express the absolute POSIX deadline on the monotonic scale the rest of the session's
        # expiry machinery uses — same conversion `runner.py::_session_credential` used to do.
        expires_at = monotonic_now + (deadline - now)
        return VoicePermissionArtifact(
            subject=subject,
            access_token=access_token,
            session_id=session_id,
            expires_at=expires_at,
            jti=jti,
            expiry_is_credentials_own=session_deadline is not None,
        )
