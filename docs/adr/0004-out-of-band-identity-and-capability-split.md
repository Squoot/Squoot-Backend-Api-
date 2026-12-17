# ADR-0004 — Out-of-band identity + capability/tool split

**Status:** Accepted (2026-06-23; auth model verified 2026-07-16)
**Deciders:** AI concierge track
**Refines:** platform D5.8 (user-scoped tools)

## Context

The concierge acts on behalf of a signed-in user and can trigger real side-effects. If the LLM
could hold or supply identity (`user_id`, `business_id`, role), prompt injection could book, cancel,
or read data for a different user. This is the single most important security property.

The backend's real identity model was mapped from Go source and the concierge must mirror it:
`tenancy.Caller{UserID, Memberships[]}`, roles `Owner=1 … Receptionist=4` (**lower = more
privileged**), checked via `Caller.HasRole(businessID, min)` = `role <= min`; tokens are mode-scoped
(client-mode carries empty memberships, business-mode populates them). Enforcement in the backend
happens on every call from the verified caller, **not** from anything a client says.

## Decision

Two cooperating rules:

1. **Identity travels out-of-band, never as an LLM argument.** The verified `Principal`
   (`user_id`, business memberships with `StaffRole`, the user-scoped token) is built server-side
   from the session and injected into the LangGraph `RunnableConfig` under a fixed key. Tool
   wrappers read it via a `RunnableConfig` parameter that LangChain **hides from the tool schema
   the model sees**. Tools **fail closed** (`PermissionError`) if no principal is present. The
   principal is deliberately **not** in graph state (state is model-observable and checkpointed).

2. **Capability/tool split.** The `@tool` is a thin wrapper (reads principal, passes intent-only
   args). The real logic — and RBAC/data-scoping keyed on the *verified* principal — lives in a
   capability function against the backend. A tricked model can express intent but **cannot escalate
   scope**.

The `Principal` shape mirrors the backend's `RoleSet`/`tenancy.Caller` so it is signature-stable
across the stub→real swap.

## Alternatives considered

- **Pass identity in the prompt / as a tool arg** — directly enables impersonation via injection.
  Rejected outright.
- **Enforce RBAC in the tool wrapper only** — mixes transport and policy; the backend must still
  enforce independently. We keep the wrapper thin and put policy in the capability + backend.

## Consequences

- **+** The model literally cannot see or forge identity; authorization is defense-in-depth across
  capability *and* backend.
- **+** The split makes the P2 MCP swap a wrapper change (ADR-0007).
- **−** Every tool must thread the injected config and every capability must ownership-check intent
  args (authentication ≠ authorization — a real risk called out in the research). This is a
  standing implementation obligation, encoded in the spec.
- **Note:** authorization proves *who calls*, not *what they may touch*; capabilities must check
  ownership of intent args (e.g. "does this principal own booking #999?").

## References

- `src/concierge/tools/principal.py`, `tools/__init__.py` (`_principal`, fail-closed)
- `src/concierge/brain/state.py` (principal intentionally absent)
- Backend: `internal/platform/tenancy/tenancy.go`, `internal/platform/authtoken/authtoken.go`
- OWASP MCP Security Cheat Sheet; RFC 8693 (token exchange) — see ADR-0007
