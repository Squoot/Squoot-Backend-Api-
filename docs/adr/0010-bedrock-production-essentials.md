# ADR-0010 — Bedrock production essentials

**Status:** Accepted (2026-07-16)
**Deciders:** AI concierge track
**Refines:** platform D1.3/D1.5 (tiered Claude on Bedrock)
**Relates:** ADR-0009

## Context

Running Claude on Bedrock in production has non-obvious requirements that affect correctness, cost,
and latency. These must be settled before P1 wiring, not discovered in incidents.

## Decision

Adopt the following as P1 requirements:

1. **Cross-region inference profiles are mandatory.** Current Claude models are **not** invokable by
   base model ID on demand (HTTP 400). Use `us.anthropic.claude-*` geographic profiles (or the ARN);
   global profiles where available. The `CONCIERGE_BEDROCK_MODEL_FAST`/`_DEEP` env values are these
   profile IDs. **Smoke-test streaming + `bind_tools` on the exact profile ID early** — there is a
   reported `ChatBedrockConverse.stream()` + tools issue on cross-region profiles that also affects
   voice time-to-first-token.

2. **Prompt caching on the static prefix.** The system prompt + tool schemas are static per turn →
   cache them (reads ≈ 0.1× input price). Mind the **minimum checkpoint size** (4,096 tokens for the
   Claude 4.5-generation). Breakeven is a >30% hit rate, trivially exceeded.

3. **Prefer `ChatBedrockConverse` (Converse API)** over `ChatBedrock` (InvokeModel-era) for new
   wiring — uniform tool-calling and streaming. (`brain/model.py` currently uses `ChatBedrock`;
   switch at P1 after the streaming+tools smoke test.)

4. **Service tiers by workload.** User-facing turns on **Standard** (or **Priority** if latency
   demands); background/eval/proactive-worker jobs on **Flex** or **Batch** (−50%). Provisioned
   throughput is legacy for Claude.

5. **Model tiering** (D1.3): a **fast** tier for routing / voice-latency-sensitive turns, a **deep**
   tier for hard reasoning; selected per graph node via `ModelTier`. The voice path (ADR-0005) must
   use the fast tier + streaming and keep heavy tool round-trips off the critical path to hold the
   < ~1s / 200–400ms TTFT budget.

6. **Throttling discipline.** SDK adaptive retry + exponential backoff with jitter (≥ 1-min window
   for per-minute quotas), client-side token budgeting, SQS-buffer bursty work (the worker), monitor
   RPM/TPM quota consumption from day one; cross-region/global profiles double as the failover layer.

7. **Guardrails: optional, selective.** ~30% latency overhead (serial input+output passes); if used,
   apply narrowly (output-side PII redaction, a small denied-topics set), not the full suite on every
   hop. They are model-boundary controls, not agent-action controls — our confirm-gate + capability
   RBAC (ADR-0008) are the action controls.

## Alternatives considered

- **Base model IDs / on-demand** — impossible for current Claude. N/A.
- **Provisioned throughput** — legacy for Claude; service tiers replace it.
- **No prompt caching** — leaves ~90% cost / ~85% latency on the table for a static prefix.
  Rejected.

## Consequences

- **+** Correct model access, materially lower token cost and latency, resilient under throttling.
- **−** Prompt caching requires keeping the cached prefix stable (prompt/tool-schema churn breaks
  the cache) — a mild constraint on prompt iteration. Tool-description changes already gated by CI
  (ADR-0007), so this aligns.
- **Config surface:** the fast/deep profile IDs are required in non-dev; the config already
  fail-fasts when a model is actually built.

## References

- `src/concierge/config/` (model tiers, profile IDs), `brain/model.py`
- AWS: Bedrock inference profiles; prompt caching; service tiers; quotas & throttling playbook;
  langchain-aws `ChatBedrockConverse` + issue #239
