# ADR-0015 — The proactive worker runs on Lambda, suggests only, and hands off to a live turn

**Status:** Accepted (2026-12-11)
**Deciders:** AI concierge track (owner accepted the Lambda design, 2026-12-11; feature
`concierge-agent-parity` decisions D1–D4)
**Amends:** [ADR-0009](0009-aws-runtime-ecs-not-agentcore.md) for the worker only. ADR-0009 mapped
the proactive worker to `svc_workers` on ECS. Live turns stay on ECS, unchanged.
**Refines:** [ADR-0006](0006-async-three-scopes.md) scope (c), proactive background work;
`docs/ARCHITECTURE.md` §6c.
**Relates:** ADR-0004 (out-of-band identity), ADR-0008 (structural confirm), ADR-0011 (Langfuse),
ADR-0013 (backend-minted tokens).

## Context

The concierge only answers. It never starts anything: no "you're due for a trim", no "an earlier
slot opened at your usual place". The owner made proactive work a non-negotiable product goal on
2026-12-11 (`concierge-agent-parity` D2). It is the one change in that feature that creates bookings
that would not otherwise happen.

`ARCHITECTURE.md` §6c has described a proactive worker since the start: the same brain, run without
a live caller, acting per `user_id`, never booking unattended. It was a seam
(`src/concierge/worker/`) because two things were missing: backend events and push. One of those is
no longer true, and the platform has moved on in other ways.

**What exists today (verified 2026-12-11):**

- **Push exists in Go.** `squoot_be` has a durable APNs push queue with retries and expiry
  (`internal/realtime/push_queue.go`, push-delivery-hardening #1604). A push is a `push_deliveries`
  row written in the same transaction as its feed row.
- **Messaging exists in dev IaC.** SNS topics `user-events`, `order-events`, `notification-events`
  and SQS `agent-jobs` (with a DLQ), fed by `order-events` and `user-events`
  (`squoot_IaC/envs/dev/main.tf:1520-1536`). The Go task role can already publish to all three
  topics (`be_sns_publish`, `envs/dev/main.tf:1560-1574`).
- **Go does not publish to SNS yet.** It has a transactional outbox pattern
  (`internal/business/outbox.go`, `internal/booking/outbox.go`), used today for search availability,
  and an in-process reminder scan loop (`internal/booking/reminders.go`).
- **An idle ECS worker service exists.** `svc_workers` runs on Fargate Spot with desired count 0
  (`envs/dev/main.tf:915-940`). It is at zero because `python -m concierge.worker` logs "not
  implemented" and exits 0, and ECS restarted it every 50 s when it ran.
- **A Lambda-on-SQS precedent exists.** `modules/email-sender` is an arm64 Python Lambda consuming
  the `email-outbound` queue.

**The shape of the work.** A background job is short (≈10–20 s, mostly waiting on Go and the model),
per user, and bursty. Most jobs are skipped in about a second by cheap checks (opt-in, quiet hours,
caps). Volume tracks bookings, not wall-clock time. Nothing in it needs a browser, a file system or
a long session.

## Decision

**Background runs execute on AWS Lambda, triggered by the existing SQS `agent-jobs` queue. They
run the same brain in a read-only routine mode, end in at most one suggestion, and never hold or
book. A tap on the suggestion opens a normal live `/v1/chat` turn, where booking follows the usual
hold → explicit yes → confirm path.**

1. **Trigger.** Go publishes booking events to SNS; SNS fans them out to `agent-jobs`.
   EventBridge Scheduler writes one-time wake-ups (for example "rebook check for user X at T") to
   the same queue. One queue, one consumer.
2. **Compute.** A Lambda function `concierge-worker`, packaged as a container image from this
   repo's `Dockerfile` (a new `worker-lambda` target on the same base as `api` and `worker`).
   arm64, 1024 MB, 60 s timeout. The SQS event source mapping uses batch size 1, partial batch
   responses and maximum concurrency 20. Visibility timeout 360 s; three receives, then the DLQ.
3. **Cheap checks first, no model.** Idempotency (a running/done claim on `concierge:job:{job_id}`, released on failure), kill switch, opt-in, quiet
   hours in the user's time zone, frequency cap, and "trigger still valid". Any failure records a
   skip reason and ends the job (FR-021).
4. **Identity.** The worker asks Go for a routine token for the job's `user_id`: read-only, one
   user, 15 minutes. It builds a `Principal` from it. The model never sees it (INV-002).
5. **Brain.** The same `build_graph`, with initiator = routine. The catalog is filtered to read
   tools before the model is bound. Input is a fixed routine instruction, the trigger facts and the
   memory card. Output is a structured suggestion, or none.
6. **Verify, store, push.** The suggestion message must pass the reply verifier with no remaining
   claim, or it is dropped (FR-026, D6). A kept suggestion is stored in Redis with an owner and an
   expiry. Go is asked to push it. The push carries the short message and the suggestion id only
   (INV-007).
7. **Tap.** iOS opens the concierge and sends the first `/v1/chat` turn with the suggestion id. The
   API checks the owner against the verified caller, checks expiry, re-checks the slot live, and
   adds the suggestion as turn context. The brain restates it and asks. A yes goes through
   `hold_*` → gate → interrupt → confirm, exactly as for any other turn.
8. **Fallback.** If Lambda is rejected later (cost, cold starts, VPC limits), the same worker code
   runs as a long-polling consumer on `svc_workers`. The handler is written so the entry point is the
   only difference. Once Lambda is live in an environment, `svc_workers` is removed there.

The contracts (job message, push payload, Go routes, tap reference) are in
`_spec/features/concierge-agent-parity/companions/contracts.md`.

### How the invariants are enforced

These are the `concierge-agent-parity` invariants. Each is held by structure, not by prompt.

- **INV-001 — no booking side-effect without a live yes.**
  - The routine-mode catalog contains read tools only. No `hold_*`, no `confirm_*`, no calendar
    write. A tool the model names that is not in the catalog cannot run; the gate has nothing to
    hold.
  - The routine token Go mints is read-only. Go refuses any write made with it, so a bug in the
    catalog filter still cannot commit. That is a second, independent layer.
  - Holds expire in 300 s, so a held slot would be gone before most people see a push. This is why
    background runs suggest instead of holding (D1).
  - The only path to a booking is a live turn after a tap. It goes through the unchanged confirm
    gate (ADR-0008).
- **INV-002 — identity comes only from the job's user id.**
  - The job message's `user_id` is the only identity input. No other field, and no model output,
    can name a user.
  - Go resolves it server-side into a token scoped to that one user. The worker never holds a
    long-lived user credential, and never a credential that can act for other users.
  - The token travels out-of-band in `RunnableConfig`, as on the live path (ADR-0004).
- **INV-004 — a warm instance keeps nothing about a user between jobs.**
  - A Lambda microVM belongs to an instance, not a run. It is reused warm, possibly for another
    user. So isolation must hold in code.
  - Only shared clients live at module level (HTTP session, Redis client, compiled graph). Nothing
    per user.
  - The `Principal`, token, memory card and conversation state are built inside the job and dropped
    at its end. The runner builds the memory card per job; a routine run never uses the live card cache.
  - Background runs use their own throwaway thread id, so no checkpoint is shared with a live
    conversation.
  - A test runs two jobs for different users back to back on one warm handler and checks the second
    sees nothing of the first (TC-049).

## Alternatives considered

- **ECS `svc_workers` long-poll consumer (the fallback).** The service already exists. It is a
  sound design and the worker code is the same. It loses on shape: it bills all the time, even with
  nothing to do (≈ $30 a month for 2 × 0.5 vCPU / 1 GB arm, against ≈ $1–2 for Lambda at 10k
  users). Scaling on queue depth needs custom autoscaling the `ecs-service` module does not have
  yet (ADR-0009 notes it scales on CPU). Fargate Spot can reclaim a task mid-job; retries cover that,
  but it is one more failure mode. Kept as the fallback.
- **AgentCore Runtime.** Rejected for the same reasons as in ADR-0009: a per-session microVM model
  built for long interactive sessions, a different invocation path, Terraform support that trails
  the API, and lock-in. A background job is neither long nor interactive.
- **Per-user VMs or sandboxes** (the OpenClaw / Grok Bot pattern of a persistent agent box per
  person). Rejected (D4). No routine needs a browser, a shell or a file system. A persistent per-user
  box is exactly the state INV-004 forbids, it costs money per user while idle, and it widens the
  attack surface for nothing.
- **Go-only templated nudges** (Go's reminder loop sends "Time to rebook?" with no AI). Cheap and
  simple, and Go already has the scan loop and push. Rejected as the main design because it cannot
  pick a real free slot at the user's usual venue and staff, check it against their calendar, or
  word it for them. That is what makes a nudge worth tapping. It stays as the fallback for the
  message text if verifier drops exceed 10% (assumption A5): the brain picks the option, a fixed
  template words it.
- **Hold the slot in the background run, so the tap only needs a yes.** Rejected (D1). It moves a
  write into an unattended run and breaks INV-001 and Constitution P5. Holds also expire in 300 s.

## Consequences

- **+** Costs nothing when idle and scales with queue depth. Estimated infrastructure cost, model
  tokens excluded, us-east-1, 5 jobs per user per month (half skipped in ≈1 s, half running ≈15 s
  at 1 GB):

  | Users | Jobs / month | Lambda | SQS + SNS + Scheduler | Logs, alarms, NAT | Total |
  | --- | --- | --- | --- | --- | --- |
  | 10k | 50k | $0 (inside the free tier) | ≈ $0 | ≈ $0.50 | **≈ $1–2 / month** |
  | 100k | 500k | ≈ $48 | ≈ $0.45 | ≈ $2 | **≈ $50 / month** |

  Lambda bills wall-clock time, including waiting on Go and the model, so run length is the main
  cost driver. Prices are from the AWS pricing pages as of 2026-12; re-check before budgeting.
  Detail: `concierge-agent-parity/references.md` § Infrastructure cost.
- **+** One brain. The worker drives the same graph as live turns (Constitution P6). No second
  reasoning path to keep in step.
- **+** The safety model gets stronger, not weaker. A background run has fewer tools than a live
  one, and its token can only read.
- **+** Bounded blast radius. Concurrency 20 protects Go, Redis and model quotas. The kill switch
  (disable the event source mapping, or `CONCIERGE_WORKER_ENABLED=false`) stops new runs in seconds
  without a deploy (FR-033).
- **−** A second runtime to operate: a Lambda function, its image tag, its alarms, and a deploy step
  in `deploy.yml`.
- **−** Cold starts of ≈2–5 s per new instance. Acceptable for background work; nobody is waiting.
- **−** Lambda has no equivalent of ECS `secrets[]`. The worker must read its secrets from Secrets
  Manager at cold start. `concierge.config` has no such loader today; it is new code.
- **−** The worker must reach the concierge's Redis (`svc_search_cache`, the RediSearch task) and
  Go over Cloud Map, so it runs in the VPC with its own security group and needs ingress rules on
  both.
- **−** New companion work in other repos: Go events, the routine token, the push route; IaC; iOS
  tap handling. Phase 2 cannot reach a real phone until those land. The worker is built against the
  stub backend and a local queue first.
- **Watch:** if job volume grows large and steady, an always-on consumer can become cheaper than
  Lambda. Re-check at 1M jobs a month.

## References

- Feature: `_spec/features/concierge-agent-parity/` — `specification.md` FR-020…FR-035,
  INV-001…INV-007, A1; `references.md` § Phase 2 design, Decisions D1–D8, Constitution-gate notes
  (P7 requires this ADR before IaC lands).
- Contracts: `_spec/features/concierge-agent-parity/companions/contracts.md`; companion drafts for
  Go, IaC and iOS in the same folder.
- `docs/ARCHITECTURE.md` §6c; `src/concierge/worker/`.
- `squoot_IaC/envs/dev/main.tf` (`module "messaging"`, `module "svc_workers"`, `be_sns_publish`);
  `squoot_IaC/modules/messaging`, `modules/email-sender`.
- `squoot/squoot_be/internal/realtime/push_queue.go`, `internal/booking/reminders.go`,
  `internal/business/outbox.go`.
- AWS: Lambda with SQS (partial batch responses, maximum concurrency, visibility timeout ≥ 6 ×
  function timeout); EventBridge Scheduler one-time schedules; Lambda, SQS, SNS and Scheduler
  pricing pages.
