# ADR-0003 — Stub the backend behind a protocol seam

**Status:** Accepted (2026-06-23)
**Deciders:** AI concierge track
**Forced by:** the backend gap (verified against `squoot_be` source, 2026-07-16)

## Context

The booking domain the concierge needs — provider discovery, availability, create/reschedule/cancel
booking, waitlist — **does not exist in the Go backend yet.** Verified directly against source:
24 migrations, **none** create appointments/bookings/waitlist/availability/slot tables; **no** such
routes; only `allow_online_booking`-style boolean flags on `businesses`. The full model lives only
in `_spec/dbschema/` design docs (a proposed v2 schema). There is also **no MCP surface** in the
backend and **no service/delegated auth** (see ADR-0004, ADR-0007).

Blocking all AI work until backend Phases 7–13 land would serialize two tracks that can run in
parallel.

## Decision

Introduce a **`BookingBackend` protocol seam** whose method contracts are modeled on the backend's
designed data model (`schema.dbml` — `IntEnum`s matching the `smallint`/`iota+1` convention). Back
it today with a **`StubBackend`** returning deterministic fixtures shaped like the eventual
entities (e.g. availability engineered so "2pm is taken, next is 3pm / next day" reasoning runs;
`create_booking` returns a synthetic `booking_ref`). When the real endpoints land, swap the
implementation — **tool signatures, the brain, prompts, and evals are untouched.**

Gate stubbing behind config: `CONCIERGE_USE_STUB_TOOLS=true` (default).

## Alternatives considered

- **Wait for the backend** — serializes the roadmap; wastes the parallelism. Rejected.
- **Call the (nonexistent) endpoints and mock at the HTTP layer** — couples the concierge to a wire
  format that isn't designed yet; less faithful than typed contracts. Rejected.

## Consequences

- **+** The AI track proceeds now; the brain exercises real reasoning paths against realistic data.
- **+** The swap to real endpoints (or MCP — ADR-0007) is a single wrapper class, signature-stable.
- **+** Contracts modeled on `schema.dbml` mean the concierge and backend converge on one shape.
- **−** Stub data can mask integration surprises; mitigated by keeping contracts faithful and by an
  integration phase (P2) when endpoints exist.
- **Dependency:** the real swap is blocked on backend Phases 7–13 **and** a delegated-auth
  mechanism (ADR-0004/0007) — both tracked as external blockers.

## References

- `src/concierge/tools/backend.py` (`BookingBackend` protocol, `StubBackend`, `# P2: McpBackend`)
- `src/concierge/tools/contracts.py` (schema.dbml-mirroring models)
- `docs/TOOL-CONTRACTS.md`
