# ADR-0006 — Asynchronous at three scopes

**Status:** Accepted (2026-07-16)
**Deciders:** AI concierge track
**Relates:** ADR-0001, ADR-0009

## Context

"The concierge must be asynchronous" means three distinct things at three scopes. Conflating them
leads to either under-building (a blocking request path) or over-building (a proactive worker before
its dependencies exist). The user confirmed all three are in scope.

## Decision

Design for async at three explicit scopes:

**(a) Non-blocking I/O — already true.** The whole service is `async`/`await` (FastAPI handlers,
tool wrappers, graph nodes, backend seam). One process serves many concurrent conversations without
thread-blocking; isolation is by `thread_id` in a shared checkpoint store, so N stateless replicas
scale horizontally behind a load balancer (ADR-0009 covers the scaling *signal*).

**(b) Long-running turns — streamed, never blocking (P1).** A turn (plan → several tool calls →
maybe deep-tier escalation) streams over **SSE** via `astream_events`: tokens, tool-activity
markers, then structured action results the client renders as cards. Independent tool calls within a
turn run concurrently (`asyncio.gather`, bounded). The confirm gate is a **pause, not a block**: it
interrupts and returns control, resuming on a later request.

**(c) Proactive / background work — a separate runtime (`worker/`, fast-follow).** A backend event
("slot freed / waitlist match") off a queue drives the **same brain headlessly**, per `user_id`,
and emits a push offer. It **never books unattended** — it hands back to the interactive path to
confirm+book (ADR-0008). It is a separate process/ECS task (maps to `svc_workers`; SQS + Fargate
worker, backlog-per-task scaling). Blocked on backend **events + push**, which don't exist yet.

Underpinning both (b) and (c): **durable, Redis-checkpointed sessions** keyed
`<user_id>:<session_id>`, so a gate-pause survives and a tap-to-resume works.

## Alternatives considered

- **Treat "async" as only non-blocking I/O** — under-builds; misses the proactive product promise
  (the Geoffrey waitlist demo).
- **Build the proactive worker now** — over-builds; it has no event source or push channel and no
  token source for autonomous action (ADR-0004). Seamed now, built fast-follow.

## Consequences

- **+** Responsive turns; horizontal scale; a committed shape for proactive outreach without
  premature build.
- **−** The proactive runtime is a real second deployable (own scaling/failure domain) and is
  gated on external backend work; tracked as a blocker.

## References

- `src/concierge/worker/` (`ProactiveWorker`, `ProactiveEvent`)
- `src/concierge/api/` (SSE), `src/concierge/memory/` (checkpointer seam)
- `docs/ARCHITECTURE.md §6`
