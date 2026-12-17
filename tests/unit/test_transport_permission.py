"""Verify the voice permission artifact in isolation (voice-concurrency-control #23).

FR-001, FR-009, FR-010, INV-002, INV-003 — TC-001, TC-010, TC-011, TC-038, TC-039, TC-045.

Exercises :class:`~concierge.transport.permission.HmacPermissionVerifier` directly, against REAL
JWTs signed by the test signer (``tests/unit/_helpers.py::mint_test_artifact``) — never a hand-built
double that skips verification. ``test_transport_runner.py`` covers the SAME rejections through the
real ``/webrtc/offer`` endpoint; these tests pin down the verifier's own contract so a future change
to the offer wiring can't silently stop exercising one of the four required rejection categories.
"""

from __future__ import annotations

import time

import jwt
import pytest

from concierge.transport.permission import (
    VOICE_ARTIFACT_AUDIENCE,
    VOICE_ARTIFACT_ISSUER,
    PermissionRejected,
    PermissionRejectionReason,
    VoicePermissionArtifact,
)

from ._helpers import TEST_PERMISSION_SECRET, mint_test_artifact, permission_verifier_for_tests


class TestValidArtifact:
    def test_a_correctly_signed_unexpired_artifact_verifies(self) -> None:
        """FR-009/TC-010: the verified identity and access token are extracted, no authentication
        performed — this is a signature check against a known key, nothing more."""
        verifier = permission_verifier_for_tests()
        raw = mint_test_artifact(subject="user-42", access_token="brain-token-abc")

        artifact = verifier.verify(raw, now=time.time(), monotonic_now=1_000.0)

        assert isinstance(artifact, VoicePermissionArtifact)
        assert artifact.subject == "user-42"
        assert artifact.access_token == "brain-token-abc"

    def test_expires_at_is_re_expressed_on_the_monotonic_scale(self) -> None:
        """The deadline is POSIX seconds at source; the returned value must be on the SAME
        monotonic scale ``VoiceCredentialBinding``/``SessionCredential`` use, or a session expires
        immediately or effectively never.

        ``act`` here is an opaque string carrying no ``exp``, so this also pins the fallback:
        without a readable credential expiry the artifact's own window is used.
        """
        verifier = permission_verifier_for_tests()
        raw = mint_test_artifact(now=1_000_000.0, expires_in=30.0)

        artifact = verifier.verify(raw, now=1_000_000.0, monotonic_now=500.0)

        assert artifact.expires_at == pytest.approx(530.0)

    def test_session_deadline_comes_from_the_act_token_not_the_admission_window(self) -> None:
        """The artifact's ``exp`` is the ~30s ADMISSION window (`squoot_be`'s DefaultArtifactTTL);
        the SESSION must live as long as the credential it keeps presenting to the brain.

        Deriving it from the artifact capped every real call at ~30s and ended it mid-conversation
        with the "session has timed out for security" notice.
        """
        now = 1_000_000.0
        act = jwt.encode(
            {"sub": "user-1", "exp": int(now) + 900},
            "unrelated-key-32-bytes-or-longer-xxxxx",
            algorithm="HS256",
        )
        verifier = permission_verifier_for_tests()
        raw = mint_test_artifact(now=now, expires_in=30.0, access_token=act)

        artifact = verifier.verify(raw, now=now, monotonic_now=500.0)

        # 900s from the act token, NOT 30s from the artifact.
        assert artifact.expires_at == pytest.approx(1_400.0)

    @pytest.mark.parametrize(
        ("label", "act"),
        [
            ("unparseable", "not-a-jwt"),
            (
                "no exp claim",
                jwt.encode(
                    {"sub": "user-1"}, "unrelated-key-32-bytes-or-longer-xxxxx", algorithm="HS256"
                ),
            ),
            (
                "already expired",
                jwt.encode(
                    {"sub": "user-1", "exp": 1_000_000 - 10},
                    "unrelated-key-32-bytes-or-longer-xxxxx",
                    algorithm="HS256",
                ),
            ),
        ],
    )
    def test_an_unusable_act_expiry_falls_back_to_the_admission_window(
        self, label: str, act: str
    ) -> None:
        """Fails CLOSED: a credential whose expiry cannot be read (or is already past) must fall
        back to the artifact's short window, never grant an unbounded session."""
        verifier = permission_verifier_for_tests()
        raw = mint_test_artifact(now=1_000_000.0, expires_in=30.0, access_token=act)

        artifact = verifier.verify(raw, now=1_000_000.0, monotonic_now=500.0)

        assert artifact.expires_at == pytest.approx(530.0), label

    def test_the_act_token_is_never_verified_only_read(self) -> None:
        """INV-003: ``act`` is the BRAIN's credential — the brain authenticates it per turn. This
        module reads its ``exp`` to set a local deadline and makes no authorization decision, so a
        token signed with an unrelated key is still accepted (and still useless to a forger, since
        the brain rejects the token itself)."""
        now = 1_000_000.0
        act = jwt.encode(
            {"sub": "user-1", "exp": int(now) + 600},
            "a-totally-unrelated-key-32-bytes-long!!",
            algorithm="HS256",
        )
        verifier = permission_verifier_for_tests()
        raw = mint_test_artifact(now=now, expires_in=30.0, access_token=act)

        artifact = verifier.verify(raw, now=now, monotonic_now=500.0)

        assert artifact.access_token == act
        assert artifact.expires_at == pytest.approx(1_100.0)


class TestFourRejectionCategories:
    """FR-010/TC-011: absent, malformed, expired, signature-invalid — all four MUST be reachable
    and MUST be distinguishable from one another."""

    def test_absent_artifact_is_rejected(self) -> None:
        verifier = permission_verifier_for_tests()
        with pytest.raises(PermissionRejected) as exc_info:
            verifier.verify(None, now=time.time(), monotonic_now=0.0)
        assert exc_info.value.reason is PermissionRejectionReason.ABSENT

    def test_empty_string_artifact_is_rejected_as_absent(self) -> None:
        """An empty header value is functionally "nothing presented", not a malformed token."""
        verifier = permission_verifier_for_tests()
        with pytest.raises(PermissionRejected) as exc_info:
            verifier.verify("", now=time.time(), monotonic_now=0.0)
        assert exc_info.value.reason is PermissionRejectionReason.ABSENT

    def test_not_a_jwt_is_rejected_as_malformed(self) -> None:
        verifier = permission_verifier_for_tests()
        with pytest.raises(PermissionRejected) as exc_info:
            verifier.verify("this-is-not-a-jwt", now=time.time(), monotonic_now=0.0)
        assert exc_info.value.reason is PermissionRejectionReason.MALFORMED

    def test_missing_required_claim_is_rejected_as_malformed(self) -> None:
        """A well-formed, correctly-signed JWT that simply lacks ``act`` (the brain access token)
        is not a usable artifact — this service has nothing to forward to the brain."""
        verifier = permission_verifier_for_tests()
        claims = {
            "sub": "user-1",
            "exp": time.time() + 60,
            "aud": VOICE_ARTIFACT_AUDIENCE,
            "iss": VOICE_ARTIFACT_ISSUER,
        }
        raw = jwt.encode(claims, TEST_PERMISSION_SECRET, algorithm="HS256")
        with pytest.raises(PermissionRejected) as exc_info:
            verifier.verify(raw, now=time.time(), monotonic_now=0.0)
        assert exc_info.value.reason is PermissionRejectionReason.MALFORMED

    def test_wrong_audience_is_rejected_as_malformed(self) -> None:
        """FR-010: a token minted for a different audience (e.g. the general API bearer token)
        must not verify here — replaying it as a voice permission artifact must fail."""
        verifier = permission_verifier_for_tests()
        raw = mint_test_artifact(**{"aud": "some-other-audience"})
        with pytest.raises(PermissionRejected) as exc_info:
            verifier.verify(raw, now=time.time(), monotonic_now=0.0)
        assert exc_info.value.reason is PermissionRejectionReason.MALFORMED

    def test_wrong_issuer_is_rejected_as_malformed(self) -> None:
        verifier = permission_verifier_for_tests()
        raw = mint_test_artifact(**{"iss": "some-other-issuer"})
        with pytest.raises(PermissionRejected) as exc_info:
            verifier.verify(raw, now=time.time(), monotonic_now=0.0)
        assert exc_info.value.reason is PermissionRejectionReason.MALFORMED

    def test_expired_artifact_is_rejected_as_expired(self) -> None:
        verifier = permission_verifier_for_tests()
        raw = mint_test_artifact(now=1_000.0, expires_in=-1.0)
        with pytest.raises(PermissionRejected) as exc_info:
            verifier.verify(raw, now=1_000.0, monotonic_now=0.0)
        assert exc_info.value.reason is PermissionRejectionReason.EXPIRED

    def test_expiry_instant_itself_is_rejected(self) -> None:
        """Inclusive expiry — an artifact presented exactly at its deadline is already dead."""
        verifier = permission_verifier_for_tests()
        raw = mint_test_artifact(now=1_000.0, expires_in=0.0)
        with pytest.raises(PermissionRejected) as exc_info:
            verifier.verify(raw, now=1_000.001, monotonic_now=0.0)
        assert exc_info.value.reason is PermissionRejectionReason.EXPIRED

    def test_wrong_signature_is_rejected_as_signature_invalid(self) -> None:
        """A well-formed, unexpired artifact signed with a DIFFERENT key — a forged artifact must
        be distinguishable from an absent or expired one (FR-010's four categories)."""
        verifier = permission_verifier_for_tests()
        raw = mint_test_artifact(secret="a-completely-different-secret-key-value")
        with pytest.raises(PermissionRejected) as exc_info:
            verifier.verify(raw, now=time.time(), monotonic_now=0.0)
        assert exc_info.value.reason is PermissionRejectionReason.SIGNATURE_INVALID

    def test_tampered_payload_is_rejected_as_signature_invalid(self) -> None:
        """A syntactically valid three-part JWT whose payload was edited after signing — the
        signature no longer matches, which is exactly what verification must catch."""
        verifier = permission_verifier_for_tests()
        raw = mint_test_artifact(subject="user-1")
        header, payload, signature = raw.split(".")
        tampered_payload = payload[:-4] + ("A" if payload[-4] != "A" else "B") + payload[-3:]
        tampered = f"{header}.{tampered_payload}.{signature}"
        with pytest.raises(PermissionRejected) as exc_info:
            verifier.verify(tampered, now=time.time(), monotonic_now=0.0)
        assert exc_info.value.reason in (
            PermissionRejectionReason.SIGNATURE_INVALID,
            PermissionRejectionReason.MALFORMED,
        )


class TestNeverAuthenticatesOrAuthorizes:
    """INV-003/TC-039: this module verifies a signature and binds an identity. It must never brand
    a rejection or an artifact with anything resembling a role, scope, or "who is allowed to do
    what" decision — under ANY input, valid or adversarial.
    """

    @pytest.mark.parametrize(
        "raw",
        [
            None,
            "",
            "garbage",
            mint_test_artifact(subject="admin"),
            mint_test_artifact(subject="' OR 1=1 --"),
            mint_test_artifact(**{"role": "owner", "scope": "all"}),
        ],
    )
    def test_verify_never_raises_anything_but_permission_rejected_or_returns_an_artifact(
        self, raw: str | None
    ) -> None:
        """Regardless of what a forged/adversarial token CLAIMS (even a "role"/"scope" claim
        smuggled in), the only two outcomes are: a verified artifact (subject + access token +
        expiry — nothing else) or a :class:`PermissionRejected`. There is no third code path where
        this module decides "this subject may do X" — the returned type has no such field."""
        verifier = permission_verifier_for_tests()
        try:
            artifact = verifier.verify(raw, now=time.time(), monotonic_now=0.0)
        except PermissionRejected:
            return
        # A "role"/"scope" claim smuggled into an otherwise-valid artifact is simply not read —
        # VoicePermissionArtifact has no field for it (see the dataclass itself). `session_id`
        # is squoot_be's lease handle (`sid`), an opaque id the release names — it grants nothing.
        # `jti` is the grant's unique id, read only so a call can refuse a repeated restart
        # permission (T-2, FR-046); `expiry_is_credentials_own` says whether `expires_at` is the
        # credential's own deadline (T-11). Both are facts about the token's lifetime/identity,
        # neither is a role, scope or "who may do what" decision.
        assert set(VoicePermissionArtifact.__dataclass_fields__) == {
            "subject",
            "access_token",
            "expires_at",
            "session_id",
            "jti",
            "expiry_is_credentials_own",
        }
        assert artifact.subject  # nothing more is asserted about identity: no role, no scope

    def test_rejection_reasons_carry_no_authorization_semantics(self) -> None:
        """The four rejection reasons describe VERIFICATION outcomes (signature/shape/freshness),
        never an authorization outcome (e.g. "forbidden", "insufficient role")."""
        names = {reason.value for reason in PermissionRejectionReason}
        assert names == {"absent", "malformed", "expired", "signature_invalid"}


class TestBackendSessionId:
    """The ``sid`` claim: squoot_be's lease id, which its session-end release keys on."""

    def test_a_sid_claim_is_carried_through_verbatim(self) -> None:
        verifier = permission_verifier_for_tests()
        raw = mint_test_artifact(now=1_000_000.0, sid="275d9ea25f7898da903a549ea1a22b9f")

        artifact = verifier.verify(raw, now=1_000_000.0, monotonic_now=500.0)

        assert artifact.session_id == "275d9ea25f7898da903a549ea1a22b9f"

    @pytest.mark.parametrize("sid", [None, "", 42], ids=["absent", "empty", "not-a-string"])
    def test_an_absent_or_unusable_sid_is_none_not_a_rejection(self, sid: object) -> None:
        """A backend that predates the claim still admits calls; the release just falls back to
        the connection id (and keeps 404ing until the backend catches up)."""
        verifier = permission_verifier_for_tests()
        extra = {} if sid is None else {"sid": sid}
        raw = mint_test_artifact(now=1_000_000.0, **extra)

        artifact = verifier.verify(raw, now=1_000_000.0, monotonic_now=500.0)

        assert artifact.session_id is None
