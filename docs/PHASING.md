# Concierge — Phasing & Sequencing

> How the concierge build sequences against the backend and the two scope tiers already in the plan
> docs. Milestones M-AI1/2/3 come from `docs/Project plan/components/01-ai-agent.md §4`.

## Scope tiers (already in the plan — pick per commercial call)

- **Lean MVP** (`MILESTONES.md`): **one hardcoded happy-path flow** ("book/reschedule by voice"),
  ~6 eng-weeks, **off the critical path**, M4 target ~1 Oct 2026. No general NLU, no eval harness,
  no prompt registry, minimal guardrails.
- **Full concierge** (`components/01-ai-agent.md`): ~30 eng-weeks — general multi-intent NLU,
  memory, evals, prompt versioning, full guardrails/governance. This is the fast-follow target.

This repo's phasing lets you *stop at the lean tier* (P0–P1 + a narrow tool set) or *continue to the
full tier* (P2–P4) without rework.

## Phases

| Phase | Deliverable | Depends on | Milestone |
|---|---|---|---|
| **P0** | **Scaffolding** — repo skeleton, config, stub tools, empty LangGraph graph, FastAPI health, CI, Dockerfile. No logic. | — | — |
| **P1** | **Text brain + stub tools** — graph reasons, slot-fills, calls stub tools, **structural two-phase confirm gate** (hold→interrupt→confirm), text chat end-to-end (SSE), Redis checkpointer (`<user_id>:<session_id>`), Langfuse Cloud tracing + OTel correlation. Bedrock essentials: `us.anthropic.*` profiles, **prompt caching** on the static prefix, prefer `ChatBedrockConverse` (smoke-test streaming+tools). Idempotency keys + per-tool flags wired into the stub capability layer. | P0 | **M-AI1** |
| **P2** | **Real tools (REST → curated MCP)** — swap stubs for the real backend behind the `BookingBackend` seam (ADR-0007); attenuated/delegated token per call (ADR-0008); ownership checks; per-audience tool visibility. Curated MCP server only when a trigger fires. | backend Phases 7–13 + **delegated-auth mechanism** | — |
| **P3** | **Voice stage** *(built; since 2026-10-12 the pipeline is OpenAI Realtime only — ADR-0014 superseded the cascade described here, which was removed with its ElevenLabs vendor)* — build the decided Pipecat cascade (ADR-0012, `VOICE.md`): `transport/` pipeline (Silero VAD + smart-turn → ElevenLabs Scribe v2 Realtime STT → brain via internal SSE → ElevenLabs Flash TTS) as a third entrypoint on a new `svc_voice`; WebRTC ingress (NLB/STUN, TURN decision); iOS Pipecat SDK (RTVI + SmallWebRTC); action cards over RTVI; barge-in; fast-tier + streaming to hold < ~1s first audio (heavy tools off the critical path, spoken acks). Spoken confirm/decline at the gate reuses `brain/graph.py::classify_confirmation` **untouched** — no brain change; see `docs/VOICE.md §8`. | P1, iOS WP2.8 re-point (LiveKit SDK → Pipecat SDK), WebRTC ingress IaC, speech-vendor keys (OpenAI Realtime since ADR-0014) | **M-AI2** |
| **P4** | **Observable / evaluated / governed** — eval harness (golden set) on prompt/tool changes, prompt registry/versioning, selective Guardrails, PII retention/consent/delete, persistent learned memory (structured prefs) graduated to production. | P1, P2 | **M-AI3** |
| **fast-follow** | **Proactive worker** (`svc_workers`) — event-driven waitlist watcher on the same brain, per `user_id`, push offer → hand back to confirm path. | backend **events + push**; ADR-0006 | — |

## Hard dependencies & blockers

1. **Booking backend (Phases 7–13)** blocks P2 (real tools). P0/P1 run *now* against stubs, in
   parallel — the whole point of the stub decision (AI-D3 / ADR-0003). **Co-design the two-phase
   hold/confirm + idempotency into the endpoint contract now**, before the endpoints are built
   (ADR-0008).
2. **Delegated/service auth** — **specified, pending Go implementation**
   ([ADR-0013](adr/0013-concierge-behind-the-backend-delegation-token.md)). The backend has no
   service-account/API-key/token-exchange path (verified: `authtoken` is HS256 symmetric, no JWKS),
   so the concierge cannot verify a user's own token without holding a key that *mints* one —
   rejected against INV-009. Instead squoot_be authenticates the user and mints a short-lived
   delegation token (`sub`+`act`+`aud`+scopes) for the concierge audience. The verification side is
   **built** (`api/verifier.py`) and ships inert until a secret is configured; the minting side and
   the `/ai/*` proxy endpoints are **net-new backend work** (blocks P2 real-mode + the worker).
3. **Voice-foreground decision** — **resolved** (ADR-0012: Pipecat cascade + ElevenLabs, separate
   I/O stage; superseded by ADR-0014's OpenAI Realtime front, and the cascade removed 2026-10-12).
   What blocked P3: WebRTC ingress IaC (NLB/STUN + TURN decision), speech-vendor account/keys, and
   the iOS WP2.8 re-point to the Pipecat SDK. None of it is needed for P0/P1.
4. **Backend events + push** block the proactive worker (ADR-0006). Waitlist tools are seamed in P1
   so this is a later addition, not a rewrite. Also gated on iOS always-listening feasibility.
5. **Ingress routing** for the chat endpoint (Cloud Map via monolith vs ALB path rule) and a
   **request-based autoscaling** option on `modules/ecs-service` — net-new IaC (see `DEPLOYMENT.md`).

## Sequencing recommendation

Build **P0 now** (this PR), then **P1** to reach a demoable text concierge that books against stubs —
this proves the brain + action loop and gives a working artifact independent of the backend
timeline. The voice stack is decided (ADR-0012, now ADR-0014) — line up its P3 prerequisites (WebRTC
ingress, speech-vendor keys, iOS SDK re-point) while P1 is built. Start P2 the moment the backend
availability/booking endpoints exist.
