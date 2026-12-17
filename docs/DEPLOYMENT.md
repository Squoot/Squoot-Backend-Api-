# Deployment — Squoot AI Concierge on AWS

> How the concierge is embedded into the platform's AWS infrastructure (`squoot_IaC`, Terraform).
> Grounded in the verified state of the live `envs/dev` estate. Decisions: [ADR-0009](./adr/0009-aws-runtime-ecs-not-agentcore.md)
> (ECS runtime), [ADR-0010](./adr/0010-bedrock-production-essentials.md) (Bedrock),
> [ADR-0011](./adr/0011-observability-langfuse-cloud.md) (observability).
>
> This document **describes** the target infra. Applying it is a change in `squoot_IaC`, tracked as
> a separate task — nothing here is applied by this repo.

## The good news: the home already exists

- **`svc_agents`** ECS service is **already applied** (not a TODO) on the generic
  `modules/ecs-service` pattern — wired to the cluster, VPC, private subnets, Cloud Map service
  discovery (`agents.squoot-dev.local`), the `enable_bedrock` toggle, and `high_availability`. It
  currently runs the **nginx placeholder** (no real image/env/secrets/ALB).
- **`svc_workers`** exists as the sibling pattern for the proactive worker (ADR-0006).
- **ECR repo `squoot/agents`** exists (immutable tags, scan-on-push, cross-account dev pull).
- The agents **task roles** are already in CI PassRole and the CloudWatch alarm list.
- **Redis (ElastiCache `t4g`, engine 7.1, no AUTH)** and **Postgres (RDS 16, `t4g`)** are provisioned.
- Region **us-east-1**, **ARM64/Graviton** universal (matches the concierge Dockerfile).

So making the concierge real is **mostly config**, plus two genuine decisions (autoscaling and the
Redis engine below) — ingress is now settled by
[ADR-0013](adr/0013-concierge-behind-the-backend-delegation-token.md).

> **Open item — the checkpointer needs RediSearch, plain ElastiCache doesn't have it.** The
> LangGraph checkpointer (`langgraph-checkpoint-redis`, P1) stores checkpoints as Redis JSON and
> queries them via `FT.SEARCH` — this is architectural to the package, not a config flag. OSS
> ElastiCache for Redis (the engine provisioned above) does not bundle RediSearch; `asetup()` fails
> outright against it (verified locally: `ResponseError: unknown command 'FT._LIST'`). Before P1
> ships to a real environment, the Redis choice must move to either **Amazon MemoryDB for Redis**
> (added RediSearch-compatible search in 2024 — stays managed, in the spirit of ADR-0009) or a
> self-managed Redis Stack image (loses "managed," more ops surface). Local dev/CI point
> `CONCIERGE_REDIS_URL` at `redis/redis-stack-server` in the meantime.

## Topology

```
   iOS ──► CloudFront ──► ALB (HTTP) ──► target group ──► svc_be (Go monolith)   ◄── today: only be
                                              ╎
                              ┌───────────────┴─── INGRESS DECISION ────────────────┐
                              │  no path routing / no API Gateway exists today        │
                              │  (i)  Go backend → concierge over Cloud Map (internal) │  ◄ established pattern
                              │  (ii) new ALB target group + listener rule /v1/chat*   │  ◄ net-new HCL
                              └────────────────────────────────────────────────────────┘

   ECS cluster (Fargate, ARM64, us-east-1)
     ├─ svc_agents   ── uvicorn :8080  ── API + brain     ── attach Redis + RDS SGs
     ├─ svc_workers  ── consumer loop  ── proactive worker ── internal / Cloud Map only (fast-follow)
     └─ svc_voice    ── Pipecat pipeline ── voice I/O stage (P3, ADR-0014) ── WebRTC ingress:
                        NLB/public-IP + STUN (ALB is HTTP-only; TURN relay = open decision);
                        calls svc_agents /v1/chat over Cloud Map; egress → OpenAI Realtime (NAT)

     Bedrock  ◄── enable_bedrock (task-role IAM) + bedrock-runtime VPC endpoint (prod: private_endpoints)
     Secrets  ◄── squoot-dev-agents-config  (per-JSON-key :KEY:: → the CONCIERGE_ vars)
     Traces   ──► Langfuse Cloud over NAT      Logs ──► CloudWatch (awslogs)
```

## What must be done (net-new work in `squoot_IaC`)

| # | Item | Kind | Detail |
|--:|------|------|--------|
| 1 | Real image + container port | config | Point `svc_agents.image` at a real ECR tag (add an `agents_image` tfvar mirroring `be_image`, pinned by git SHA); set `container_port = 8080`. |
| 2 | Config + secrets | **done (shell)** | `aws_secretsmanager_secret "agents_config"` → `squoot-dev-agents-config` and the `secret_arns` wiring exist in `envs/dev/main.tf`; `environment` (non-secret) is set on `svc_agents`. **Values are written out-of-band** — Terraform wires ARNs only (INV-001). Remaining: the Bedrock/backend/Redis/memory-DSN keys. **Langfuse keys use the SDK-native spelling** `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_BASE_URL`, not the `CONCIERGE_` prefix — `Settings` aliases those three fields so one key set works in `.env.local` and in ECS. `LANGFUSE_BASE_URL` is **required**: the code defaults to the EU endpoint and this project is on US (`https://us.cloud.langfuse.com`). Populate with:<br>`aws secretsmanager put-secret-value --secret-id squoot-dev-agents-config --secret-string '{"LANGFUSE_PUBLIC_KEY":"pk-lf-…","LANGFUSE_SECRET_KEY":"sk-lf-…","LANGFUSE_BASE_URL":"https://us.cloud.langfuse.com"}'` |
| 3 | Bedrock | toggle | Flip `bedrock_access = true` (env-wide local; today only `svc_agents` consumes it). IAM policy + `bedrock-runtime` VPC endpoint are already coded (endpoint gated by `private_endpoints`, a prod concern; dev uses NAT). |
| 4 | Redis attach | config | Add `module.svc_agents.security_group_id` to `module.redis.allowed_security_group_ids`; pass `REDIS_URL` (no AUTH). |
| 5 | Postgres attach | config | Add the service SG to `module.rds.allowed_security_group_ids`; compose a `DATABASE_URL` into the agents secret. **Respect the one-way SG dependency rule** (services own their SG; data modules reference it — never the reverse) to avoid a Terraform cycle. |
| 6 | Ingress for the chat endpoint | **resolved** | **No public ingress.** Per [ADR-0013](adr/0013-concierge-behind-the-backend-delegation-token.md) the concierge is internal-only: the Go monolith fronts it over Cloud Map (`agents.squoot-dev.local`) behind `POST /ai/chat`, which authenticates the user, mints a delegation token, and **streams the SSE through without buffering**. Leave `attach_alb=false`; no ALB listener rule and no CDN change. The rejected option (an `/v1/chat*` path rule on `modules/alb`) would have put a user-facing door on the one service that must not have one. |
| 7 | Request-based autoscaling | **net-new** | `modules/ecs-service` autoscaling is **CPU-based**, which silently fails for LLM-bound services (tasks idle at 1–5% CPU while saturated). Add an `ALBRequestCountPerTarget` (or custom in-flight-requests) target-tracking option; scale the worker on queue backlog-per-task. (ADR-0009) |
| 8 | CI/CD pipeline | new | App images build in the **`Orkateq/squoot` monorepo** (not IaC). `agents` has no pipeline yet — add `deploy-agents.yml` mirroring `deploy-backend.yml` (buildx `--platform linux/arm64`, OIDC→ECR push SHA tag, `_deploy-ecs.yml` → `update-service`). **Add the concierge exec+task role ARNs to `local.deploy_passrole_arns`** or CI `RegisterTaskDefinition` fails on PassRole. |
| 9 | Observability | config | Add the service to `module.observability.ecs_service_names` for its CPU alarm; the `awslogs` group is automatic. Traces → Langfuse Cloud over NAT (ADR-0011). |
| 10 | Worker service | fast-follow | Wire `svc_workers` with the worker entrypoint (queue consumer, not uvicorn), internal-only; provision the event queue (SQS/Redis stream). Blocked on backend events + push. |
| 11 | Voice service | P3 | New `svc_voice` on the same `modules/ecs-service` pattern, running the `voice` build target (`docker build --target voice`, see Runtime facts below) at `container_port = 8080`. **WebRTC ingress is the genuinely new piece**: ALB is HTTP-only, so NLB or public-IP tasks + STUN, plus a UDP port range for media (not just TCP 8080) and a **TURN-relay decision** (coturn vs managed vs switching the Pipecat transport stage to Daily). Add the OpenAI Realtime key (`CONCIERGE_REALTIME_API_KEY`) to the voice secret — a voice service outside dev will not start without it (the ElevenLabs keys went with the cascade, 2026-10-12); Cloud Map access to `svc_agents`; scale on concurrent-sessions, never CPU (ADR-0009 logic applies doubly to media) — `CONCIERGE_VOICE_MAX_CONCURRENT_SESSIONS` is the per-task admission bound that pairs with that metric, and should be set at or below what one task can actually service so a full task sheds with a 503 the load balancer can retry elsewhere. Details: `VOICE.md §8`. |

## Runtime facts

- **One Dockerfile, three build targets, resolved #13.** The earlier "one image, multiple
  entrypoints, selected by command" was incompatible with "voice built with the `voice` dependency
  group so api/worker images stay slim" — a single image can't both share one dependency set and
  exclude the voice group. Resolved in favour of the slim-images requirement: `api` and `worker`
  share one slim runtime stage (base dependency set, selected by target, not by command — different
  `CMD`s baked into each target); `voice` is its own stage that re-syncs with `--extra voice`, so
  `pipecat-ai`/`aiortc`/Silero land only in the voice image. Same ARM64 image family
  either way — `docker build --target {api,worker,voice}`, each pushed as its own ECR tag.
  - `api` = `uvicorn concierge.api:app --port 8080`.
  - `worker` = `python -m concierge.worker` (queue-consumer loop).
  - `voice` = `uvicorn concierge.transport.runner:app --port 8080` — the Pipecat pipeline runner
    (`transport/runner.py`, #13), exposing `GET /healthz` (kill-switched by `CONCIERGE_VOICE_ENABLED`,
    FR-023) and `POST /webrtc/offer` for SmallWebRTC signaling. TCP 8080 for signaling/health; WebRTC
    media (SmallWebRTC/aiortc RTP+RTCP, STUN) needs UDP too — an ephemeral range, not a single port
    (Dockerfile documents `10000-10100/udp` as a placeholder; `svc_voice`'s actual security-group /
    NLB port range is item 11 below, set in `squoot_IaC`, not here).
- **Bedrock access** = `us.anthropic.*` cross-region inference profiles (mandatory); prompt caching
  on the static prefix; Flex/Batch tiers for the worker's background jobs (ADR-0010).
- **Secrets → the `CONCIERGE_` settings** map 1:1 onto `secret_arns`/`environment`; the execution
  role is auto-granted `GetSecretValue` by the module (it strips the per-key `:KEY::` suffix back
  to the bare secret ARN, which is what the IAM grant must name). The **Langfuse trio and
  `TYPESAFE_API_KEY` are the exceptions to the prefix**, carrying their SDKs' own names — see
  step 2. Prefixing one of these binds a `Settings` field to a name its SDK never reads, so the
  field looks populated beside a client authenticating with nothing.
- **No self-hosted Langfuse / OTel collector in-VPC** — the earlier "self-hosted Langfuse" wording
  was wrong (ADR-0011). Traces egress to Langfuse Cloud; logs to CloudWatch.

## Not adopted now (condition-gated — ADR-0009)

- **AgentCore Runtime** — rejected (isolation we don't need; session model fights Redis; IaC churn).
- **AgentCore Gateway** — evaluate for the MCP swap only after the backend grows service auth/OIDC
  **and** a 2nd consumer exists (its outbound auth can't forward the user's JWT today).
- **AgentCore Identity** — only if third-party OAuth (e.g. calendar sync) is added.
- **AgentCore Memory / Policy / Evaluations, Strands, Bedrock Agents** — no current use case.
