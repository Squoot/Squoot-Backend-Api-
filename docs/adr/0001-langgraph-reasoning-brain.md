# ADR-0001 — LangGraph as the portable reasoning brain

**Status:** Accepted (2026-06-23; reconfirmed 2026-07-16)
**Deciders:** AI concierge track
**Refines:** platform D1.0/D1.6 (concierge pattern; Python worker)

## Context

The planning docs carried **two divergent architectures** for the AI concierge. The locked
platform digest (`DECISIONS.md` D1.1/D1.6) specifies a *voice-first* "concierge pattern": an OpenAI
Realtime speech-to-speech foreground delegating to a Claude/Bedrock background, with a custom
tool-loop inside a LiveKit Agents worker. An older `voice-agent-architecture.md` — and the user's
own framing — specifies a **LangGraph** brain with a cascaded voice pipeline.

The reasoning layer (multi-turn dialogue, tool-calling, slot-filling, confirm-before-act, resume
across turns) is the same regardless of how audio is captured. We need one place for that logic
that both a text and a voice front end can drive, and it must be model-agnostic (we are committed
to Claude on Bedrock, so an OpenAI-locked agent framework is disqualified).

## Decision

Build **one portable LangGraph `StateGraph`** as the reasoning brain, hosting Claude via
`langchain-aws` on Bedrock. Treat "LangGraph vs LiveKit Agents" as a **category error**: LangGraph
is the *brain*; LiveKit/Realtime is a *voice transport* (see ADR-0005). Text chat drives the brain
directly today; a voice foreground drives the same brain later.

This supersedes the "custom tool-loop inside LiveKit Agents" framing **for the reasoning layer
only** — the voice-transport decision is untouched and deferred.

## Alternatives considered

- **Plain LangChain agent / hand-rolled tool loop** — no durable execution, no first-class
  human-in-the-loop, no checkpoint/replay. We would rebuild LangGraph's core badly.
- **OpenAI Agents SDK** — model-locked to OpenAI; incompatible with Claude-on-Bedrock. Rejected.
- **Strands Agents SDK (AWS)** — model-*driven* loop; philosophically opposed to the structural
  confirm-gate we require (ADR-0008). Watch, don't adopt (see ADR-0009).
- **Bedrock Agents (managed loop)** — superseded by AWS's own AgentCore direction; too little
  control over the gate. Rejected.

## Consequences

- **+** A single reasoning core reused by every front end; model-agnostic; the most production
  mileage of the open-source options (validated against current LangGraph docs).
- **+** Durable execution, checkpointing, `interrupt()` HITL, streaming, explicit routing come for
  free — all directly used by later ADRs.
- **−** LangGraph has a real learning curve and more boilerplate than a linear chain; justified here
  because the flow loops, branches, waits for a human, and must resume.
- **Caveat:** LangGraph checkpoints are *recovery snapshots*, not exactly-once durable execution —
  this forces idempotency keys on writes (ADR-0008).

## References

- `src/concierge/brain/graph.py`, `brain/model.py`, `brain/state.py`
- LangGraph persistence & durable-execution docs; `langchain-aws` `ChatBedrock`/`ChatBedrockConverse`
- Supersedes the reasoning-layer portion of platform D1.6
