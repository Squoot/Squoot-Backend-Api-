# Architecture Decision Records — `squoot_AI`

This directory holds the **Architecture Decision Records (ADRs)** for the AI concierge service.
An ADR captures one architecturally-significant decision: the context that forced it, the decision
itself, the alternatives weighed, and the consequences we accept. ADRs are immutable once
**Accepted** — a decision that changes gets a *new* ADR that supersedes the old one (the old one is
marked `Superseded by ADR-NNNN`, never edited away).

These records reconcile and extend the platform-wide decision digest
([`../../../docs/Project plan/DECISIONS.md`](../../../docs/Project%20plan/DECISIONS.md), the `Dxx`
series) for this one Python service. Where an ADR refines a platform `Dxx` decision, it says so.

## Format

Each ADR follows: **Status · Context · Decision · Alternatives considered · Consequences ·
References**. Status is one of `Proposed | Accepted | Superseded | Deprecated`. Filenames are
`NNNN-kebab-title.md`, numbered in decision order.

## Index

| ADR | Title | Status | Supersedes / relates |
|----:|-------|--------|----------------------|
| [0001](0001-langgraph-reasoning-brain.md) | LangGraph as the portable reasoning brain | Accepted | refines platform D1.0/D1.6 |
| [0002](0002-prove-text-before-voice.md) | Prove the brain in text before wiring voice | Accepted | relates D1.1 |
| [0003](0003-stub-the-backend.md) | Stub the backend behind a protocol seam | Accepted | forced by backend gap |
| [0004](0004-out-of-band-identity-and-capability-split.md) | Out-of-band identity + capability/tool split | Accepted | refines D5.8 |
| [0005](0005-voice-foreground-deferred.md) | Voice foreground deferred, seamed | Superseded by 0012 | relates D1.1/D1.13 |
| [0006](0006-async-three-scopes.md) | Asynchronous at three scopes | Accepted | new |
| [0007](0007-tool-boundary-rest-now-mcp-later.md) | REST behind the seam now, curated MCP later | Accepted | **supersedes platform D5.8/D1.0** for this service's *timing* |
| [0008](0008-permission-model-and-write-safety.md) | Tiered permission model + two-phase writes | Accepted | refines D1.7/D1.8 |
| [0009](0009-aws-runtime-ecs-not-agentcore.md) | ECS Fargate runtime; AgentCore à-la-carte later | Accepted | refines platform cloud decisions |
| [0010](0010-bedrock-production-essentials.md) | Bedrock production essentials | Accepted | refines D1.3/D1.5 |
| [0011](0011-observability-langfuse-cloud.md) | Langfuse Cloud + OTel dual-export | Accepted | corrects "self-hosted Langfuse" |
| [0012](0012-voice-stage-pipecat-cascade.md) | Voice = a separate Pipecat I/O stage driving the same brain | Superseded by 0014 (2026-10-12) | **supersedes 0005**; supersedes platform D1.1 foreground tech |
| [0013](0013-concierge-behind-the-backend-delegation-token.md) | Concierge behind squoot_be; backend-minted delegation token | Accepted | refines 0004/0008; resolves `DEPLOYMENT.md` ingress |
| [0014](0014-realtime-fast-agent-front.md) | Realtime fast agent owns the conversation; the brain keeps the work | Accepted | **amends** Constitution P6 + `voice-pipeline` INV-001; **supersedes 0012** (cascade removed 2026-10-12); resolves 0005's open door |
| [0015](0015-proactive-worker-on-lambda.md) | Proactive worker on Lambda: suggest only, tap hands off to a live turn | Accepted | **amends 0009** for the worker only; refines 0006 scope (c) |

## How these map to the code

- ADR-0004/0013 → `src/concierge/tools/principal.py`, `api/auth.py`, `api/verifier.py`
- ADR-0007/0008 → `src/concierge/tools/backend.py`, `docs/TOOL-CONTRACTS.md`
- ADR-0001/0002/0005/0012/0014 → `src/concierge/brain/`, `src/concierge/transport/`, `docs/VOICE.md`, `docs/VOICE-REALTIME.md`
- ADR-0006/0015 → `src/concierge/worker/`, `docs/ARCHITECTURE.md §6c`, `_spec/features/concierge-agent-parity/companions/`
- ADR-0009/0010/0011 → `docs/DEPLOYMENT.md`, `src/concierge/config/`, `observability/`
