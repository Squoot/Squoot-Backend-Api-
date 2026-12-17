# ADR-0011 — Langfuse Cloud + OTel dual-export

**Status:** Accepted (2026-07-16)
**Deciders:** AI concierge track
**Corrects:** the "self-hosted Langfuse" wording in earlier concierge docs
**Refines:** platform D1.4/D4.3

## Context

Earlier concierge docs described **self-hosted Langfuse via OTel**. The live infrastructure
(`squoot_IaC`, verified) has **no self-hosted Langfuse, no OTel collector, and no X-Ray** in the
VPC. The only in-VPC telemetry is CloudWatch Logs via the `awslogs` driver and CloudWatch metric
alarms. We must correct the plan to match reality and choose a tracing target.

We also need the identity model for tracing: how one user turn is correlated end-to-end across the
API, the graph, every tool call, and the LLM call.

## Decision

**Tracing target = Langfuse Cloud (SaaS) over NAT.** There is no in-VPC collector to point at;
traces egress to Langfuse Cloud. Instrument the LangGraph run with **OTel/ADOT** so the *same* spans
can **dual-export** to **CloudWatch GenAI observability** (GA Oct 2025, works on ECS, no collector)
when ops dashboards/alarms next to other AWS metrics are wanted. Langfuse remains primary for
LLM-eval UX, prompt management/versioning, and scores.

**Correlation identity model:** keep three IDs and map them deliberately —
- `session_id` (one conversation) **== `thread_id`** (LangGraph timeline) — set equal;
- `trace_id` (one turn) per Langfuse trace, with child spans for graph/tools/LLM.
- Convention: `thread_id → Langfuse sessionId`. Set `langfuse_session_id` / `langfuse_user_id` /
  tags in the invocation **metadata**, so attributes propagate to all child observations. **Gotcha:
  set them on the outermost invocation** or they are not back-filled onto the parent trace.

**PII/governance:** Bedrock model-invocation logging (logs prompts verbatim) is enabled **only after
a PII decision**. `configure_tracing()` stays a no-op until Langfuse keys are set. Learned-memory
data-rights (view/edit/delete own memory) apply to any stored conversation/preference data.

## Alternatives considered

- **Self-host Langfuse on ECS Fargate** (AWS publishes a CDK sample) — only justified by a data-
  residency requirement we don't have today; adds an operational surface. Deferred unless residency
  demands it.
- **CloudWatch GenAI observability only** — loses Langfuse's eval/prompt-management UX. We keep
  Langfuse primary and treat CloudWatch as a second exporter.

## Consequences

- **+** The plan matches the live infra; tracing works with zero new in-VPC infra; a free path to
  CloudWatch dashboards via a second OTel exporter.
- **−** Trace data leaves AWS (NAT → Langfuse Cloud) — acceptable absent a residency requirement;
  revisit if that changes.
- **Docs debt paid:** `ARCHITECTURE.md`, `CONVENTIONS.md`, and memory that said "self-hosted Langfuse"
  are corrected.

## References

- `src/concierge/observability/`, `config/` (Langfuse keys)
- `squoot_IaC` (`modules/observability` = CloudWatch alarms only; no collector)
- AWS: CloudWatch GenAI observability; AgentCore-Observability-with-Langfuse blog; Bedrock model
  invocation logging; Langfuse sessions/trace-id docs
