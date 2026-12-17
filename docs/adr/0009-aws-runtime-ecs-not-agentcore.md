# ADR-0009 — ECS Fargate runtime; AgentCore adopted à-la-carte later

**Status:** Accepted (2026-07-16)
**Deciders:** AI concierge track
**Refines:** platform cloud decisions (ECS/Fargate, us-east-1), ADR-0006

## Context

Amazon Bedrock **AgentCore** went GA (Oct 2025; Policy + Evaluations GA March 2026) as a managed
agent platform: Runtime (serverless per-session microVM hosting), Gateway (OpenAPI→MCP), Identity
(token vault + OAuth on-behalf-of), Memory, Observability, Policy, Evaluations. Meanwhile the
platform already has an **applied Terraform ECS estate**: `svc_agents` (and `svc_workers`) on the
generic `modules/ecs-service` pattern, ARM64 Fargate, us-east-1, with Redis (ElastiCache) and
Postgres (RDS) provisioned. The question: host the concierge on ECS or migrate to AgentCore?

## Decision

**Keep the concierge on ECS Fargate. Treat AgentCore as a P2+ à-la-carte menu, not a migration
target.**

**Runtime = ECS Fargate.** Our service is a *stateless* FastAPI + LangGraph process whose state
lives in Redis/Postgres. AgentCore Runtime's per-session Firecracker microVM buys isolation we don't
need (state isn't in-process), while imposing: a different ingress (`InvokeAgentRuntime` vs
CloudFront→ALB), an 8h-max / 15-min-idle session model that fights our Redis turn state, Terraform
resources that trail the API (a namespace migration is scheduled Aug 2026), and real lock-in. The
consumption pricing edge (I/O-wait free) only matters at spiky/low utilization; an always-on
0.25 vCPU task is ~$9/mo — not the axis to optimize. The API service maps to `svc_agents`; the
proactive worker (ADR-0006) maps to `svc_workers` (SQS + Fargate, backlog-per-task scaling).

**Autoscaling signal = request-based, never CPU.** LLM-bound tasks idle at 1–5% CPU while saturated
on concurrency, so CPU target-tracking silently fails. Use `ALBRequestCountPerTarget` or a custom
in-flight-requests CloudWatch metric for the API; queue backlog-per-task for the worker. **The
current `modules/ecs-service` autoscaling is CPU-based — a request-based option must be added** (an
IaC task recorded in `DEPLOYMENT.md`).

**AgentCore à-la-carte, later (explicitly supported from ECS):**
- **Gateway** — the one component worth evaluating for the stub→MCP swap (ADR-0007), **blocked
  today** by an impedance mismatch: its outbound auth is API-key/OAuth-2LO/IAM and **cannot forward
  the end-user's JWT**; its inbound JWT authorizer needs an OIDC discovery URL the Go monolith
  doesn't expose. Re-evaluate when the backend grows service auth/OIDC **and** there is a 2nd
  consumer.
- **Identity** — only if the roadmap adds third-party OAuth (e.g. Google Calendar sync); a KMS
  token vault + 3LO is painful to self-build.
- **Memory** — A/B behind the `memory/` seam when the learned-prefs pipeline is built.

**Skip:** Strands migration (model-driven loop opposes our structural gate), Bedrock Agents /
multi-agent collaboration (superseded; single-domain), Code Interpreter / Browser / Policy /
Evaluations (no use case; Policy only matters once tools flow through a Gateway; Langfuse covers
evals — ADR-0011).

## Alternatives considered

- **Migrate to AgentCore Runtime** — abandons applied Terraform, adds lock-in, session model fights
  Redis, immature IaC. Rejected as premature.
- **Pure self-hosted, never touch AgentCore** — fine, but forecloses genuinely useful à-la-carte
  wins (Gateway/Identity) if the consumer count or third-party integrations grow. We stay open.

## Consequences

- **+** Reuses the applied estate; no lock-in; full control of ingress/networking/streaming.
- **+** A clear, condition-gated path to adopt managed components exactly where they beat building
  it ourselves.
- **−** We own the identity/gateway plumbing until a trigger fires; the request-based autoscaling
  gap is real IaC work.
- **Strategic watch:** Gateway + Policy is becoming AWS's blessed agent-tool-RBAC enforcement point;
  the moment Squoot has multiple agents or external consumers, that managed layer wins.

## References

- `docs/DEPLOYMENT.md`; `squoot_IaC` `modules/ecs-service`, `envs/dev/main.tf` (`svc_agents`,
  `svc_workers`, `bedrock_access`, `private_endpoints`)
- AWS: AgentCore GA + component docs; ECS custom-metric autoscaling; Bedrock service tiers
