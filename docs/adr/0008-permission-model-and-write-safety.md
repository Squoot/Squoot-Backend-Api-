# ADR-0008 — Tiered permission model + two-phase writes + write-safety kit

**Status:** Accepted (2026-07-16)
**Deciders:** AI concierge track
**Refines:** platform D1.7 (book-only, no payment), D1.8 (always confirm)
**Relates:** ADR-0004, ADR-0007

## Context

We must define precisely **what the agent can and cannot do on the user's behalf**, and make
side-effects safe under an agent that retries and a graph that replays from checkpoints (ADR-0001's
caveat). The write scope is the **full booking lifecycle** (create/reschedule/cancel + join/leave
waitlist), each user-confirmed; never autonomous; no payments.

Research consensus: confirmation must be **structurally unskippable**, not a prompt nicety;
delegated agents get an **attenuated subset** of the user's permissions; every side-effecting tool
needs **idempotency**; the safest write is **two-phase** (propose then commit).

## Decision

**Three tool tiers:**

- **Tier 0 — read, autonomous** (`availability:read`, `bookings:read`): find slots, my bookings,
  service/staff/pricing lookup. No gate. `readOnlyHint: true` when MCP arrives.
- **Tier 1 — side-effecting, always user-confirmed, TWO-PHASE** (`bookings:write`,
  `waitlist:write`): `create_hold` proposes the action with a short TTL (~5 min; a soft hold, see the addendum) and returns a
  `hold_id` + a human-readable summary → the LangGraph **`interrupt` gate** surfaces it to the user
  → `confirm_booking(hold_id, idempotency_key)` commits. Reschedule/cancel/waitlist follow the same
  propose→confirm shape. **The backend contract makes an unconfirmed write impossible; the graph
  gate makes it unreachable; MCP elicitation (if ever) is optional garnish.**
- **Tier 2 — never-autonomous / NOT EXPOSED**: payments, refunds, staff/business management,
  anything crossing client↔business mode. **Not in the agent catalog at all** — invisible, not just
  forbidden.

**Attenuated delegation.** The concierge calls the backend with a short-lived, audience-restricted
token: `sub` = user, `act` = `squoot-concierge`, `aud` = backend, scopes = the tier subset. The
agent's ceiling is the catalog + attenuated scopes — a **subset of the user's own permissions even
for an Owner** (an Owner's concierge still can't manage staff or payouts). The backend enforces RBAC
(Owner=1…Receptionist=4, client/business mode) on every call **as if the agent didn't exist**. The
concierge **never forwards the raw user session token** (spec forbids pass-through); it uses token
exchange (RFC 8693) or a backend-minted delegation token with the same claims.

**Write-safety kit (all Tier-1 tools):**
- **Idempotency keys** — mandatory `Idempotency-Key` on every side-effecting call, **derived from
  the graph `thread_id` + turn** so a checkpoint replay cannot double-book; ~24h replay window,
  duplicate returns the cached first result (Stripe semantics).
- **Rate limits** — per **user** AND per **agent** identity; behavioral circuit breakers (action
  counts, error rates, repeated identical calls).
- **Kill switches** — per-tool feature flags (`confirm_booking` individually killable) + a global
  read-only mode; generalizes the existing `CONCIERGE_USE_STUB_TOOLS` pattern.
- **Audit** — every tool call logged with `sub`/`act`/args/result/latency/session+trace id, flowing
  into both Langfuse and the backend logs (W3C Trace Context correlation).

**Tool contract style** (Anthropic "writing effective tools"): coarse **task-level** tools over CRUD
(`find_available_slots(service, date_range, staff_pref?)` does the joins server-side); **semantic
responses** (names/labels, not UUIDs or raw `IntEnum`s — translate at the boundary); **errors written
as recovery instructions** ("hold expired; create a new hold"); **namespaced** names (`bookings_*`);
`response_format: concise|detailed`.

## Alternatives considered

- **Single-phase writes with a prompt-level confirm** — skippable by injection or a graph bug;
  rejected. Confirmation must be structural.
- **Give the agent the user's full permissions** — violates least-privilege / downhill delegation;
  a compromised agent could touch staff/payout surfaces. Rejected.
- **Elicitation as the confirm mechanism** — client support uneven, mechanics changing in the
  2026-07-28 RC; never load-bearing. Optional only.

## Consequences

- **+** Side-effects are safe under retry/replay; confirmation is guaranteed at the backend and
  enforced in the graph; the agent's blast radius is bounded by construction.
- **+** The contract is designed once, correctly, before endpoints exist.
- **−** Two-phase writes add a `create_hold` endpoint + TTL/rollback semantics the backend must
  implement; more moving parts than a single `create_booking`. Accepted — it's natural booking
  domain modeling and the safety is worth it.
- **Obligation:** capabilities must ownership-check intent args (ADR-0004); tiers/scopes must be
  enforced backend-side, not just in tool visibility.

## References

- `docs/TOOL-CONTRACTS.md`; `src/concierge/tools/` (`SIDE_EFFECTING_TOOLS`, wrappers)
- `src/concierge/brain/graph.py` (`gate` node / `interrupt`)
- Anthropic "Writing effective tools for agents"; LangGraph interrupts; RFC 8693; Stripe
  idempotency; MCP security best practices (token pass-through prohibition)

## Addendum (2026-10-07): soft hold

A hold is **soft**. `create_hold` validates the request and binds its details to the caller for
about five minutes; it does **not** block the slot against other callers. A slot taken between the
proposal and the caller's yes is therefore an expected outcome, not a fault: the commit refuses it
as `slot_taken`, nothing changes for that action, and the concierge answers with the nearest
available times (via `get_availability`) and makes no new proposal until the caller picks one.

Nothing else here moves. Always-confirm remains structural: the model's catalog has no committing
tool, and the commit runs inside the graph's `confirm` node, reachable only through an interrupt
that the caller's explicit yes resumed. The idempotency key is derived by the service (from the
thread and the hold), never supplied by the model. Because the hold does not reserve anything, no
model-facing text may describe a proposal as reserving the slot.

## Addendum (2026-10-31): `calendar:read`

A fifth scope joins Tier 0: **`calendar:read`**, for `my_calendar`, the concierge's read of the
caller's own calendar items (monorepo spec `squoot-calendar` FR-039, FR-040, INV-009;
Orkateq/squoot#1704). It does not ride on `bookings:read`: the calendar is read only behind the
caller's own calendar consent, so a token attenuated to bookings must not open it. Like the rest of
Tier 0 it is read-only and ungated by the confirm step, and the backend authorizes the call on its
own. The consent is a separate, second check: `capabilities.my_calendar` reads
`GET /v1/me/data-consents` before every calendar read, and with the calendar consent not granted
makes no calendar request at all. When squoot_be mints `scopes[]` (ADR-0013), a delegation token
for a caller who may use the calendar carries `calendar:read` beside the four.

## Addendum (2026-11-04): `my_calendar` is gated by the calendar consent alone, for now

The 2026-10-31 addendum above says a delegation token for a caller who may use the calendar carries
`calendar:read`. That minting has not happened, and it does not block the concierge's calendar read
(Orkateq/squoot_AI#231, Orkateq/squoot#1733).

**Decision.** Until squoot_be mints `scopes[]` (the general scope work, ADR-0013), `my_calendar` is
gated only by the caller's own `calendar` data consent: `GET /v1/me/data-consents` before every
read, set through `PUT /v1/me/data-consents/calendar`. The call does not need a `calendar:read`
claim in the token. Both routes already exist in squoot_be (`internal/auth/handler.go`), so no
backend code is needed.

**Why it works today.** The token carries no `scopes` claim yet, and `Principal.has_scope` reads an
absent claim as granted. `TOOL_SCOPES` still maps `my_calendar` to `calendar:read`, so a token that
does carry a `scopes` claim without it is refused. The backend also authorizes each call on its own.

**When the scope work lands.** `calendar:read` is added to the concierge token beside the four
others, and the scope check applies to `my_calendar` as the map already declares. The consent check
stays: the scope bounds what the token may call, the consent records what the caller allowed.

This supersedes the board item Orkateq/squoot#1496, which is closed.

## Addendum (2026-11-06): `calendar:write` — calendar item writes without confirm

A sixth scope joins the catalog: **`calendar:write`**, for the concierge's writes to the caller's
own calendar items — events, tasks and reminders — through `add_calendar_item`,
`change_calendar_item`, `mark_calendar_item_done` and `remove_calendar_item` (feature
`concierge-calendar-write`, Orkateq/squoot_AI#233). The item search they rely on,
`find_calendar_items`, is a read under `calendar:read`.

**Decision: a calendar item write is saved without the hold→confirm step, and reported back.**
The owner decided it (feature Q02, Q13), and Constitution P5 is amended the same day to match. An
item costs no one else's time, holds no slot at a business and moves no money, and the caller sees
it in the app and can undo it there, so the confirm step buys little and costs a turn on every
"remind me…". The tools are therefore not `hold_*` tools and are not in `SIDE_EFFECTING_TOOLS`:
the graph's `gate` runs them inline, with no `interrupt` and no `confirm`, and answers each
`tool_call_id` exactly once with a result the reply is written from — the item's kind, title, when
and calendar. The report-back after the write takes the place the readback before a booking has.

**Bounds** — what keeps an unconfirmed write small:

- **One item per write.** Each call creates, changes, completes or deletes exactly one item; there
  is no bulk change or bulk delete, and no write to a calendar itself (create, rename, recolor,
  delete, or the default choice).
- **The scope is never widened.** On a repeating item a write touches the occurrence the caller
  named, or "this and following", or the whole series only when the caller asked for it.
- **At most five calendar writes per caller turn.** A model step asking for more makes none of
  them and the caller is asked to split the request; a sixth write in a turn is refused.
- **Consent is read before each write.** `GET /v1/me/data-consents` is read afresh before every
  calendar write, as the 2026-10-31 addendum does before every read; with the calendar consent not
  granted, nothing is written and the caller is told where to turn calendar access on.
- **Read-only mode refuses.** The global read-only switch refuses every calendar write too, before
  any request.
- **No verified caller, no write.** The principal travels out of band; with none, every calendar
  write fails closed. Item references reach the model only as opaque handles issued in the same
  conversation.

Retry safety follows the write-safety kit: a create carries a `uid` derived by the service from
the thread and the tool call, so a retried create cannot make a second item, and every edit,
completion or deletion names the version of the item it read.

**Bookings are unchanged.** Every booking write — create, reschedule, cancel, join a waitlist —
stays Tier 1, two-phase and always confirmed. Nothing in this addendum lets a booking be written
through a calendar tool or without the caller's explicit yes. Scopes follow the 2026-11-04
addendum above: until squoot_be mints `scopes[]` (ADR-0013), the calendar writes are gated by the
caller's `calendar` consent and the bounds above, with no `calendar:write` claim needed in the
token. `TOOL_SCOPES` maps each write to `calendar:write`, so a token that does carry a `scopes`
claim without it is refused. When the scope work lands, a delegation token for a caller who may
write their calendar carries `calendar:write` beside `calendar:read`, and the consent check stays.

## Addendum (2026-12-02): model-judged consent, behind `CONCIERGE_MODEL_DECIDES`

**Context.** On the 2026-12-02 dev calls a caller said yes at least eight times at a move readback
and four holds were released without one commit. Word rules threw the yeses away: a press over the
readback re-stated it, "It was a yes" and "Yes, a moment" were not on the yes lists, and "move"
at a move readback was read as a new request. A local replay with deepseek-v4-pro judging consent
passed six of six replays with no false commit. In one earlier run, though, a model committed a
hold in the same turn it made it, with no readback. So what decides changes; the structure that
makes a commit impossible without the caller does not.

**Decision.** With `model_decides` on (`CONCIERGE_MODEL_DECIDES`, default off), the `confirm` node
asks the deep model tier for a structured verdict on the live hold, `{hold_id, verdict:
yes|no|change|question|unclear, quote, reason}`, given the hold summary, what was last said to the
caller, their words this turn and the heard facts (how much of the reply played, and whether it
was cut). Code commits only when all of these hold:

- the verdict is `yes`;
- `hold_id` is the live hold's (an opaque reference derived from it, never the backend's id);
- `quote` appears in the caller's own words this turn, so an answer the voice agent passed on in
  its own wording never commits;
- none of the stop words "no", "don't", "wait", "stop", "not", "but" (or any "n't", "hang on",
  "hold on") is in those words, whatever the model said;
- the verdict came from the deep tier. When the deep tier runs out of time the fast tier answers,
  and its `yes` never commits.

A failed check is an unclear answer: the hold stays open and the caller is asked again, and the
unclear cap still releases it. `question` is answered with read tools (`my_bookings` and the other
reads, no `hold_*` tool) while the hold stays open; `change` and `no` release the hold, and a
change's words become the caller's next turn. A tap on the confirm card, a payment or approval
report, a session that ended and a question never heard are read as before.

Each run of `confirm` judges one answer and, unless that answer resolves the gate, returns with
the outcome recorded on the hold and re-enters itself. LangGraph replays an interrupted node on
resume; a model call is not a pure function of the answer the way a word list is, so an earlier
answer must never be judged again on a replay.

**Unchanged.** The model's catalog has no tool that commits, and the judge's catalog is the one
verdict tool. The commit runs only in `confirm`, after an interrupt. Identity stays out of band;
the commit is idempotent; one write is held at a time.

**Also under the flag.** Voice turns run on the deep tier, with the fast tier as the timeout
fallback. The API stops re-stating a readback over a barge-in and stops asking the short question;
the heard facts go to the model with the words. The ask-first and caller-pick word checks are
skipped, and one hard check replaces them: a held time must be one a `get_availability` or
`find_openings` result returned. One owner rule stays on under the flag as well (2026-12-12, "book
my usual", grading G-D32): no hold or waitlist join from history alone on the caller's first
mention of their usual. It is a product rule, not a reading of which option the caller meant. Each turn's context names today's date and time, the time zone,
the caller's first name and whether a location is shared.
