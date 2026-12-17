# ADR-0007 — REST behind the seam now, curated MCP later

**Status:** Accepted (2026-07-16)
**Deciders:** AI concierge track
**Supersedes (timing of):** platform D5.8 / D1.0 ("backend exposes a user-scoped MCP server; agent
is an MCP client") — the *end state* is retained; the *when* and the *shape* are refined here.
**Relates:** ADR-0003, ADR-0004, ADR-0008

## Context

The original proposition: "the backend exposes **all** its tooling via **discoverable** MCP." Both
halves were pressure-tested against current (2025–2026) MCP practice and the concrete Squoot
situation: **one first-party consumer** (the concierge), **one backend team**, **~10 tools**, and
**endpoints that don't exist yet**.

Findings:
- **Curation won industry-wide.** GitHub's MCP server ships opt-in toolsets, a `--read-only` flag,
  per-tool config, and OAuth scope filtering; Block ships only engineer-authored servers; an entire
  MCP-gateway industry exists to impose allowlists. "All tools" is the configuration mature
  deployments walked away from.
- **Dynamic discovery is an attack surface** (tool poisoning, rug-pull, description-as-prompt-
  injection) and makes the tool contract silently mutable. `tools/list` should be **scope-filtered**
  (draft SEP-1881): a client-mode user's agent must not even *see* business-management tools.
- **MCP fails the consumer-count test here.** Token overhead (~10 tools ≈ 2–5K schema tokens) is
  noise; the transport hop is small; the real cost is **operational** — an OAuth 2.1 resource
  server + authorization server split, RFC 9728 metadata, RFC 8707 audience validation, and token
  exchange, all to talk to ourselves. MCP earns its keep with **multiple consumers / cross-team
  contract / third-party access**, none of which is true today.
- **The protocol is still moving** in load-bearing places (the 2026-07-28 RC makes the core
  stateless, removes sessions, changes elicitation, adds a Tasks extension).

## Decision

**Keep the tool boundary in-process now; introduce a curated MCP surface only when a second
consumer appears.** Concretely:

1. Tools stay in-process LangGraph tools (ADR-0004). Capabilities call, through the
   `BookingBackend` seam (ADR-0003), a **small, versioned, agent-facing REST surface the Go team
   owns** — designed **as if it were a curated MCP catalog**: task-level, per-audience,
   scope-scoped. The endpoints don't exist yet, so this is the moment to co-design them with
   two-phase writes and idempotency **first-class** (ADR-0008), not retrofitted.
2. **Discovery is static:** a versioned, code-reviewed catalog (`docs/TOOL-CONTRACTS.md` +
   `schema.dbml`-mirroring contracts). Per-audience binding — client-mode principal binds the
   consumer tool set; business-mode binds a role-filtered set. **Tool-description changes are
   breaking changes** requiring eval re-runs in CI.
3. **Promote to a real MCP server when any trigger fires:** a 2nd consumer (an externally-hosted
   voice foreground, a web agent, partner/third-party agents), another team consuming the catalog,
   or a marketplace/ecosystem play. Build shape at that point: **stateless streamable HTTP**,
   OAuth 2.1 resource server on the existing AS, **RFC 8707 audience validation**, **scope-filtered
   `tools/list`** (SEP-1881), honest tool annotations, **token exchange (never pass-through)**.
   Because the capability layer is already principal-aware and intent-only, this stays a wrapper
   change — exactly the seam ADR-0003 was built for.

**AWS note:** if/when MCP is introduced, evaluate **AgentCore Gateway** (OpenAPI → managed MCP) —
but only after the backend grows service auth / an OIDC issuer (ADR-0009 records the impedance
mismatch: Gateway cannot forward the end-user's JWT today).

## Alternatives considered

- **Backend ships an "all tools, discoverable" MCP server now** (the original proposition) — fails
  curation, discovery-security, and consumer-count tests; builds an OAuth RS/AS to talk to
  ourselves before any endpoint exists. Rejected as the *now* design; retained as a *later* target
  in curated form.
- **AgentCore Gateway now** — blocked by the JWT-forwarding impedance mismatch and immature
  Terraform; premature. Deferred to the trigger conditions.

## Consequences

- **+** Lowest latency and operational surface today; the contract is co-designed for safety from
  day one; the MCP lift is deferred to when it actually pays off, and is a wrapper change when it
  does.
- **−** We must hold the discipline of designing the REST surface *as if* it were MCP (curated,
  versioned, per-audience) so the later lift stays cheap — an explicit obligation in the spec.
- **Governance:** tool descriptions are executable contract; they go under eval + CI review.

## References

- `src/concierge/tools/backend.py`, `tools/__init__.py`; `docs/TOOL-CONTRACTS.md`
- MCP Authorization spec (2025-06-18); MCP security best practices; SEP-1881 (scope-filtered
  discovery); Anthropic "Writing effective tools for agents"; RFC 8707; RFC 8693
