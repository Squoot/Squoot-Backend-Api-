# ADR-0013 — The concierge is an internal service behind squoot_be, reached with a delegation token

**Status:** Accepted (2026-08-02)
**Deciders:** AI concierge track (user decision, 2026-08-02)
**Refines:** [ADR-0004](0004-out-of-band-identity-and-capability-split.md) (out-of-band identity —
this ADR says where the identity *comes from*), [ADR-0008](0008-permission-model-and-write-safety.md)
(the attenuated delegation it assumes now has a concrete mechanism)
**Relates:** ADR-0009 (ECS estate), ADR-0012 (voice stage), `DEPLOYMENT.md` item 6 (ingress)

## Context

Three facts collided.

**1. The service had no authentication boundary.** `api/auth.py` base64-decoded the bearer token's
claims and trusted them. Any well-formed JWT with a `sub` granted that user's identity, history, and
pending confirm-gate. A `TODO(P2)` promised verification "against the backend's JWKS".

**2. There is no JWKS.** `squoot_be/internal/platform/authtoken` signs client tokens with
**symmetric HS256 secrets** — separate access and refresh secrets, issuer `squoot-client`, no OIDC,
no introspection endpoint, no public key. The promised mechanism does not exist and cannot be built
without changing how the whole platform issues tokens.

The consequence is the crux: an HMAC secret **verifies and mints with equal ease**. Giving the
concierge the backend's client access secret so it could check a user's token would also give it the
power to forge *any* user's token, platform-wide. A container compromise in the one Python service
on the estate would become total platform compromise. INV-009 ("the agent's ceiling is a subset of
the user's; no raw token pass-through") forbids exactly this.

**3. The concierge should have no user-facing exposure.** The product direction is that squoot_be is
the single front door and the AI is another internal service behind it. That is also the standard
shape for this problem — a BFF/API gateway fronting internal services, with RFC 8693-style token
exchange at the boundary — and it happens to dissolve the key-distribution problem in (2): if the
backend is the only thing that ever authenticates a user, it can be the **minter** rather than the
concierge being a second verifier of user credentials.

`DEPLOYMENT.md` item 6 has been sitting open as an undecided ingress question. This resolves it.

## Decision

**The concierge is an internal service. squoot_be authenticates the user and mints a short-lived,
attenuated delegation token scoped to the concierge audience; the concierge verifies that token and
nothing else.**

### Topology — control plane through the backend, media plane direct

```
iOS ──(user JWT)──► squoot_be              ← the only public front door for control
                       │ authenticates (existing auth.Authenticate)
                       │ mints a delegation token (aud=squoot-concierge, sub=user)
   text  ────────────► ├─► svc_agents  POST /v1/chat       (private, Cloud Map)
   voice ────────────► └─► svc_voice   POST /webrtc/offer  (private, Cloud Map)
                                            └──► svc_agents /v1/chat   ← per-turn, NOT via Go
iOS ◄──── SRTP / UDP media ───────────────► svc_voice       (public media ports only)
```

**Signaling** goes through the backend, so `svc_voice`'s HTTP surface stays internal and nothing
publicly addressable has to verify a credential. **Media** does not: WebRTC audio is UDP/SRTP with
keys pinned during the SDP exchange, and a REST monolith cannot proxy it without becoming an SFU.
The split is deliberate and is the same one LiveKit/Daily/Twilio use — a control-plane token issued
by the application, a media path that bypasses it.

**Per-turn brain calls are NOT proxied through Go.** `svc_voice → svc_agents` is direct. Routing
every turn through the monolith would put a hop in the hot path that the voice latency budget cannot
afford, and the delegation token is precisely what makes the direct call safe.

### The token contract

- **Signing:** HS256 under a secret shared *only* between squoot_be and the concierge, **distinct
  from every user-token secret**. Unlike the client access secret, this key mints nothing outside
  the concierge audience — a concierge compromise cannot forge a user session. Rotation accepts two
  secrets during an overlap window.
- **Claims:** `iss=squoot-be`, `aud=squoot-concierge`, `sub=<user_id>`, `act={"sub":"squoot-be"}`
  (RFC 8693 actor — this is what marks the token as delegated rather than a direct grant),
  `roles={mode, businesses[{business_id, staff_role}]}` copied from the verified client token,
  `scopes[]` (ADR-0008: `availability:read`, `bookings:read`, `bookings:write`, `waitlist:write`,
  `calendar:read` from ADR-0008's 2026-10-31 addendum, and `calendar:write` from its 2026-11-06
  addendum),
  a short `exp`, `jti`, and `sid` so a backend logout can be correlated.
- **Backend endpoints:** `POST /ai/chat` (**must stream the SSE through, not buffer it** — buffering
  would erase the first-token latency the whole design is built around) and `POST /ai/voice/offer`,
  both behind `auth.Authenticate`.

`StaffRole` (`tools/principal.py`) already matches `tenancy.Role` exactly, so no translation is
needed at the boundary.

### Verification

The concierge pins HS256 (the token header never selects the algorithm — that is how `alg: none` and
HMAC/RSA confusion attacks work), pins `iss` and `aud`, enforces `exp`/`nbf` with a small leeway,
requires the claims it depends on to be *present* rather than merely valid-if-supplied, and requires
`act.sub`. A raw squoot_be client token therefore fails on four independent counts — wrong secret,
`iss=squoot-client`, no `aud` claim at all, no `act` — which closes the raw-token pass-through that
was a standing INV-009 deviation.

Whether verification is real is a function of **configuration, not of `CONCIERGE_ENV`**: with no
delegation secret set, a dev verifier is selected and the process refuses to serve outside dev/test.

## Alternatives considered

- **Share squoot_be's client access secret with the concierge.** The obvious move, and the reason
  this ADR exists. It hands a minting key to the least-hardened service on the estate; a compromise
  forges any user's token platform-wide. Rejected against INV-009.
- **Introduce OIDC/JWKS across the platform** so the concierge verifies an asymmetric user token.
  Architecturally the cleanest long-term answer and worth revisiting, but it is a change to how the
  entire platform issues credentials, for one consumer. Rejected as disproportionate for MVP; the
  delegation token is forward-compatible with it (the same `act`/`aud`/`scopes` shape survives a
  later move to RS256).
- **mTLS between services, with identity passed in a header.** Authenticates the *service* but not
  the *user*; the concierge would be trusting an unsigned assertion of who the caller is, which is
  weaker than today's forgeable JWT, not stronger. Rejected.
- **Proxy every turn through Go, including the voice stage's per-turn brain calls.** Simplest
  topology and a single audit point, but it puts a monolith hop inside the speech-to-first-audio
  budget and makes SSE pass-through a hard requirement on the hottest path. Rejected; the control
  plane goes through Go, the per-turn path does not.
- **Keep the user's token and have the concierge verify nothing, relying on the backend to authorize
  each call** (the status quo, per ADR-0003's "stubs make this safe"). True while tools are stubbed
  and false the moment they are not: the *conversation* — history, pending gates — is authorized by
  the concierge alone and was never protected. Rejected.

## Consequences

- **+** The concierge holds no credential that is useful anywhere else. Blast radius of a compromise
  is one audience, bounded by `scopes[]` and a short `exp`.
- **+** ADR-0008's attenuated delegation stops being aspirational; `SPECIFICATION.md` blocker 2
  moves from "does not exist" to "specified, pending Go implementation".
- **+** Resolves `DEPLOYMENT.md` item 6: no ALB path rule or public ingress for `svc_agents`.
- **+** The concierge is unreachable from the internet, so the auth boundary is defence in depth
  rather than the only thing standing between a stranger and a user's booking history.
- **−** **Requires Go work before it can be switched on.** The verifier ships inert: with no secret
  configured the dev verifier is selected, so nothing breaks and nothing is protected either. This
  is the one part of the decision that cannot be completed in this repo.
- **−** A shared symmetric secret is operational surface: it needs Secrets Manager, a rotation
  runbook, and the two-secret overlap the verifier already implements.
- **−** Two services must agree on a claim shape with no compile-time link between them. Mitigated
  by pinning the contract here and testing the concrete rejection cases (including a real
  backend-shaped client token) in `tests/unit/test_auth.py`.
- **Cross-track:** iOS re-points chat and voice-offer calls from the concierge to the backend's
  `/ai/*` endpoints; `squoot_IaC` drops any public ingress for `svc_agents` and wires Cloud Map,
  keeping only UDP media ports public for `svc_voice`.

## References

- `src/concierge/api/verifier.py` (the trust decision), `api/auth.py` (claims → `Principal`)
- `tests/unit/test_auth.py` — notably the raw-client-token-under-a-shared-secret case
- `squoot_be/internal/platform/authtoken/authtoken.go` (HS256, `RoleSet`, issuer separation)
- ADR-0004 (out-of-band identity), ADR-0008 (scopes, two-phase writes), ADR-0012 (voice topology)
- RFC 8693 (OAuth 2.0 Token Exchange) — the `act` claim and the delegation pattern
