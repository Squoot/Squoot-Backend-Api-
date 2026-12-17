# ADR-0002 — Prove the brain in text before wiring voice

**Status:** Accepted (2026-06-23)
**Deciders:** AI concierge track
**Relates:** platform D1.1 (voice concierge pattern), ADR-0001, ADR-0005

## Context

The single biggest unknown in the concierge is **voice latency** (time-to-first-audio, barge-in,
turn-taking), and the voice foreground is also the one place the two plan docs genuinely disagree
(ADR-0005). None of that is needed to prove that the *reasoning* — discovery, availability,
clash-checking, confirm-before-book — actually works.

## Decision

Sequence the build so the **text concierge (milestone M-AI1) ships first**: the LangGraph brain
reasons and calls (stubbed) booking tools end-to-end over a text API before any voice work begins.
Voice is a separable later phase (P3 / M-AI2) that wraps the *same* brain.

## Alternatives considered

- **Build voice-first (per the locked D1.1 framing)** — front-loads the riskiest, slowest-to-debug
  surface and blocks the reasoning work behind an audio pipeline. Rejected.
- **Build both in parallel** — doubles the surface area for a pre-product team and couples the
  brain's iteration speed to the voice stack. Rejected for MVP.

## Consequences

- **+** De-risks by isolating reasoning correctness from audio latency; text is trivially testable
  and traceable.
- **+** The text API is independently useful (in-app text chat is a real modality, not just a test
  harness).
- **−** The flagship *voice* demo lands later; acceptable because the brain — the hard part — is
  proven and portable by then.

## References

- `docs/PHASING.md` (P1 = M-AI1 text; P3 = M-AI2 voice)
- `src/concierge/api/` (text front end), `src/concierge/transport/` (deferred voice seam)
