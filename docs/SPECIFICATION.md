# Specification — Squoot AI Concierge

> **Scope of this document.** The complete, testable specification for the AI concierge: everything
> that must be true for the functionality to work. Format follows the platform `_spec` convention
> (`FR` functional requirements, `INV` invariants, `SC` success criteria) extended with a subsystem
> breakdown, the two-phase booking contract, and the dependency ledger. **WHAT and WHY** — the
> HOW lives in `ARCHITECTURE.md`, the decisions in `adr/`, sequencing in `PHASING.md`, tool detail
> in `TOOL-CONTRACTS.md`, the voice stage in `VOICE.md`, and infra in `DEPLOYMENT.md`.
>
> Traceability: every `FR`/`INV` is tagged with the ADR(s) it derives from. Requirements are
> **capability-level**, independent of phase; `PHASING.md` says *when* each is built.

---

## 1. Purpose

Squoot's iOS client needs a **voice-and-text booking concierge**: a user can say or type
"book a haircut with Geoffrey at my salon Friday around 2pm" and the assistant discovers the
provider, checks availability, detects clashes, offers alternatives and a waitlist, and — on the
user's explicit confirmation — books, reschedules, or cancels against the platform backend. It is
the product's differentiator and the one Python service in an all-Go platform.

The concierge must be **safe** (it can trigger real side-effects on a user's behalf, so identity and
authorization are load-bearing), **scalable** (many concurrent users, horizontally), **observable**
(every turn and tool call traceable), and **extensible** (new domains/tools/modalities added without
a rewrite). It must interact with the backend through a stable seam that starts as stubs and becomes
real endpoints — later a curated MCP surface — without changing the brain.

---

## 2. Actors & roles

- **Signed-in consumer (client-mode)** — books/reschedules/cancels their own appointments, joins
  waitlists, asks read-only questions. Carries **no** business memberships.
- **Business staff (business-mode)** — the same, plus role-scoped staff capabilities in future
  phases. Roles: `Owner(1) > Superadmin(2) > Admin(3) > Staff(4)` (lower = more privileged, matching
  `business_members.role`; the earlier Manager/Receptionist scheme was retired by squoot_be
  migration 000074).
- **The concierge service** — acts *on behalf of* a signed-in user with an **attenuated subset** of
  that user's permissions (`act = squoot-concierge`). Never a first-class actor with its own data
  access.
- **The proactive worker** — a non-conversational runtime acting per `user_id` on backend events
  (fast-follow).
- **Backend (`squoot_be`)** — the authority for identity, RBAC, and all booking data.

---

## 3. User stories

- **US1** — As a consumer, I want to ask (in text or voice) to book a service with a specific
  provider at a rough time, so that I get a confirmed appointment without navigating the app.
- **US2** — As a consumer, when my preferred time is taken, I want to be offered the nearest
  alternatives and the option to join a waitlist, so that I still get served.
- **US3** — As a consumer, I want the concierge to check my existing bookings for clashes before
  proposing a time, so that I don't double-book myself.
- **US4** — As a consumer, I want to explicitly confirm before anything is booked/rescheduled/
  cancelled, so that nothing happens to my schedule without my say-so.
- **US5** — As a consumer, I want to ask read-only questions (hours, prices, "what have I booked"),
  so that the concierge is useful beyond transactions.
- **US6** — As a consumer on a waitlist, I want to be notified and offered a rebook when a slot
  frees, so that I can grab it — with a final confirmation before it's booked. *(fast-follow)*
- **US7** — As the platform, I want every concierge turn and tool call traced with the acting user,
  so that "why did it book the wrong time" is debuggable and auditable.
- **US8** — As the platform, I want the concierge to be unable to exceed the user's own permissions
  or touch another user's data, even under prompt injection.

---

## 4. Functional requirements

### 4.1 Conversation & reasoning brain  *(ADR-0001, ADR-0002)*

- **FR-001** — The system MUST accept a user turn (text now; voice later) plus a stable
  conversation identifier, and produce a natural-language response, streamed incrementally.
- **FR-002** — The system MUST maintain multi-turn conversation state so that context (resolved
  service, provider, date, prior offers) carries across turns within a conversation.
- **FR-003** — The system MUST reason over tool results to: resolve the provider, check
  availability, detect clashes against the user's existing bookings, and offer alternatives and/or a
  waitlist when the requested time is unavailable.
- **FR-004** — The system MUST select a model tier per turn (a fast default; a deep tier for complex
  turns) without changing observable behavior beyond latency/quality.
- **FR-005** — When the user's request is ambiguous or under-specified, the system MUST ask a
  clarifying question rather than guess a side-effecting action.
- **FR-006** — The system MUST operate in **English only** for MVP.

### 4.2 Identity, authentication & authorization  *(ADR-0004, ADR-0008)*

- **FR-010** — For every turn, the system MUST resolve a verified `Principal` (`user_id`, business
  memberships with role, a user-scoped token) from the request's session/bearer credential —
  server-side, never from model output.
- **FR-011** — The verified `Principal` MUST be carried out-of-band (not in the prompt, not in a
  tool's model-visible arguments, not in checkpointed graph state).
- **FR-012** — Any tool invoked without a verified `Principal` MUST fail closed (refuse to act).
- **FR-013** — Every capability MUST enforce RBAC and per-user/per-business data scoping keyed on
  the verified `Principal`, independently of anything the model produced (authorization is checked
  as if the agent didn't exist).
- **FR-014** — Every capability MUST ownership-check intent arguments (e.g. a `booking_ref` the user
  references MUST belong to the acting principal) before acting.
- **FR-015** — The concierge MUST call the backend with an **attenuated, audience-restricted** token
  (`sub`=user, `act`=concierge, scopes = the tool-tier subset), and MUST NOT forward the raw user
  session token downstream.
- **FR-016** — A client-mode principal MUST only be offered client-tier tools; business-mode adds
  role-filtered staff tools. Tools outside the principal's audience MUST NOT be visible to the model.

### 4.3 Tool layer & backend interaction  *(ADR-0003, ADR-0007, ADR-0008)*

- **FR-020** — All backend interaction MUST go through the `BookingBackend` seam; capabilities MUST
  NOT call HTTP/MCP directly.
- **FR-021** — The system MUST run against `StubBackend` when `CONCIERGE_USE_STUB_TOOLS=true`, with
  deterministic fixtures shaped like the real contracts, so the brain and evals exercise real
  reasoning paths.
- **FR-022** — Swapping the stub for the real backend (REST, later curated MCP) MUST NOT require
  changes to tool signatures, the brain, prompts, or evals.
- **FR-023** — The tool catalog MUST be **static and versioned** (no runtime open discovery). Tool
  descriptions are contract; changes MUST trigger eval re-runs in CI.
- **FR-024** — Tools MUST be **task-level** (e.g. one `find_available_slots` doing service/staff
  resolution + availability join server-side) rather than fine-grained CRUD, take **intent-only**
  args, return **semantic** fields (labels, not raw UUIDs/enum integers), and return **errors phrased
  as recovery instructions**.

**Read tools (Tier 0 — autonomous, no confirmation):**

- **FR-025** — The system MUST provide: provider/business search, business info, service pricing,
  availability lookup (service + optional staff + date window), and "my upcoming bookings".

**Write tools (Tier 1 — side-effecting, always confirmed, two-phase):**

- **FR-026** — Creating a booking MUST be **two-phase**: (1) a `create_hold` that reserves the slot
  with a short TTL and returns a `hold_id` + human-readable summary; (2) a `confirm_booking(hold_id,
  idempotency_key)` that commits — reachable only after the user's explicit confirmation.
- **FR-027** — Reschedule, cancel, and join/leave waitlist MUST follow the same propose→confirm
  shape, each requiring explicit user confirmation.
- **FR-028** — Every side-effecting call MUST carry an **idempotency key** derived from the
  conversation `thread_id` + turn, such that a retry or checkpoint replay returns the original result
  rather than creating a duplicate.
- **FR-029** — Expiry of a hold MUST roll back automatically (no orphaned reservation), and the
  system MUST surface a recoverable error instructing the model to create a fresh hold.

**Never exposed (Tier 2):**

- **FR-030** — Payments, refunds, staff/business management, and any client↔business-mode-crossing
  action MUST NOT appear in the concierge's tool catalog at all.

### 4.4 Confirm-before-act gate  *(ADR-0008)*

- **FR-035** — Before executing any Tier-1 tool, the system MUST restate the exact action (service,
  staff, date, time, business) and obtain the user's explicit confirmation.
- **FR-036** — The confirmation MUST be enforced **structurally** in the graph (a gate that pauses
  the run and returns control to the user), not merely requested in the prompt.
- **FR-037** — A paused confirmation MUST survive across turns and process restarts, and MUST resume
  the exact pending action on the same conversation when the user confirms.
- **FR-038** — The backend contract MUST make an unconfirmed write impossible (a booking cannot be
  created without a prior valid hold), so no client, prompt injection, or graph bug can skip
  confirmation.

### 4.5 Sessions, memory & concurrency  *(ADR-0001, ADR-0006)*

- **FR-040** — Each conversation MUST have a stable identifier used as both the session id and the
  graph `thread_id`; turn state MUST be keyed such that concurrent conversations are fully isolated.
- **FR-041** — Turn/session state (transcript, working slots, pending confirmation) MUST persist in a
  shared checkpoint store (Redis), keyed `<user_id>:<session_id>`, surviving restarts.
- **FR-042** — The reasoning graph MUST be stateless so that any of N replicas can serve any
  conversation, with the checkpoint store as the single source of truth.
- **FR-043** — Long-term, cross-session preferences (favourite venue, usual service, preferred
  staff/times) MUST be storable per-user (Postgres), namespaced by `user_id`, so "book my usual"
  works on a new conversation. *(graduates later)*
- **FR-044** — A user MUST be able to view, edit, and delete their own stored preferences (data
  rights).
- **FR-045** — A conversation MUST be modality-portable: text and voice turns on the same
  `session_id` share one durable session, so a user can switch between typing and talking
  mid-conversation (including across a pending confirmation). *(ADR-0012)*

### 4.6 Asynchronous behavior  *(ADR-0006)*

- **FR-050** — A single turn MUST stream partial output (tokens, tool-activity markers, structured
  action results) over SSE, and MUST run independent tool calls within a turn concurrently.
- **FR-051** — The service MUST handle many concurrent conversations without thread-blocking
  (async I/O throughout).
- **FR-052** — *(fast-follow)* On a backend event ("slot freed / waitlist match"), the proactive
  worker MUST run the same brain headlessly for the affected `user_id`, resolve that user's
  `Principal` server-side (treating the event's user id as a lookup key, not trusted identity), and
  emit a push offer.
- **FR-053** — *(fast-follow)* The proactive worker MUST NOT book unattended; it MUST hand back to
  the interactive confirm path before any side-effect.

### 4.7 Front ends & modality  *(ADR-0002, ADR-0012, ADR-0014; design in `VOICE.md`)*

> **2026-10-12:** the voice front end is OpenAI Realtime only (ADR-0014); the STT/TTS cascade these
> requirements were first written for (ADR-0012, ElevenLabs) is removed. Read "STT transcript" as
> the vendor's transcript of the caller's own audio, and "TTS" as the realtime agent's speech.
> Action cards and tapped confirms (FR-065) went with the cascade: the gate is answered by voice.

> **2026-11-22 (D1.15 revised, `_spec/features/concierge-agent-ui`):** cards are A2UI 1.0 messages
> for the `squoot.concierge.v1` catalog inside `action {type:"a2ui", data:{messages}}`, sent only to an
> app whose `a2ui_capabilities` list the catalog; taps are A2UI actions (`a2ui_action`, replacing
> `confirm`); `deleteSurface` replaces `confirm_cleared`. Where FR-061, FR-093, FR-095 and FR-098 name
> the old card types or `confirm`, read the A2UI equivalent. The gate itself is unchanged.

- **FR-060** — The text front end MUST expose a health endpoint and a chat endpoint that resolves the
  `Principal`, injects it out-of-band, and streams the graph run.
- **FR-061** — The voice front end MUST drive the **same** brain, tools, and gate as text,
  exchanging the same versioned action protocol (`show_provider`/`show_slot`/`confirm_booking` out;
  `tapped`/`user_confirmed` in, carried as RTVI server/client messages) — without changing the brain.
- **FR-062** — On the voice path, the system MUST use the fast tier + streaming and keep heavy tool
  work off the critical path to hold the target latency (< ~1s first audio; LLM TTFT 200–400ms);
  during long tool runs the stage MUST hold the floor with a spoken acknowledgment driven by the
  stream's tool-activity markers.
- **FR-063** — The voice stage MUST be a **separate deployable, transport-only** input/output stage
  (Pipecat cascade): it converts audio to a user turn and streamed results back to audio + cards,
  and contains no reasoning, no tool access, and no identity logic. It drives the brain through the
  same internal conversation contract (SSE) the text client uses.
- **FR-064** — A voice session MUST be established from an authenticated app session (the user's
  credential presented at handshake and bound to the WebRTC session); the stage forwards that
  credential per turn so the brain resolves the identical `Principal` as for text.
- **FR-065** — The **final STT transcript** is the authoritative user turn: it is what is sent to
  the brain, traced, and answered. At the confirm gate, a spoken response is classified
  confirm/decline **by the brain's gate-resume step**, never by the voice stage; a card tap
  (`user_confirmed`) remains concurrently available and both resume the same paused run.
- **FR-066** — Barge-in: user speech during agent playback MUST stop TTS promptly and cancel the
  in-flight brain call; cancellation MUST be side-effect-safe (guaranteed by the gate + idempotency
  contract, not by the voice stage).
- **FR-067** — Each cascade layer (transport, VAD, turn detection, STT, TTS) MUST be an
  independently swappable pipeline stage; changing a vendor MUST NOT touch the brain, the action
  protocol, or the iOS contract.
- **FR-068** — Voice unavailability (vendor outage, WebRTC failure, service down) MUST NOT degrade
  the text path; the app falls back to text on the same durable session.
- **FR-069** — Raw audio MUST NOT be persisted by default; transcripts are the stored record and
  fall under the same PII retention/consent/delete regime as text. Enabling any audio recording is
  a separate explicit PII decision.
  *(Note — `concierge-pii-egress-controls` gave "the same regime as text" its first substance:
  trace masking and a bounded checkpoint TTL. It does not discharge the phrase — consent capture
  and data-subject deletion remain unbuilt for both text and voice — so this remains a forward
  reference, narrowed but still open.)*
  *(Note — amended 2026-10-07: transcripts now have a dedicated store of their own, the
  **conversation log** (`concierge-pii-egress-controls` FR-014–FR-020): the caller's words, the
  assistant's words and every tool call with its arguments and result, written to a separate
  encrypted destination with retention of 30 days or less and its own access policy, off unless a
  deployment configures it, and not enabled in production before the privacy policy discloses it.
  Retention is bounded; consent capture and data-subject deletion are still unbuilt, so the forward
  reference above stays open. Raw audio is still never persisted.)*

### 4.8 Observability, evals & governance  *(ADR-0011, ADR-0008)*

- **FR-070** — Every turn MUST emit a trace capturing the transcript, model I/O, **every tool call
  with its arguments and result**, latency breakdown, tokens, and cost. **When trace masking is
  active (`concierge-pii-egress-controls` FR-001), the free-text input/output attributes that carry
  the transcript and tool call arguments/results are replaced with a redaction placeholder; the
  structural shape of the trace — tool names, call ordering/nesting, latency, token counts, cost,
  and the session/user correlation ids — is unaffected and MUST still be captured**, so the
  debuggability this requirement exists for holds under masking.
  *(Note — 2026-10-07: what masking removes from the trace — the transcript, model output, and
  tool arguments and results — is available verbatim, for authorised debugging and eval curation,
  in the conversation log when one is configured (`concierge-pii-egress-controls` FR-014–FR-020).
  The trace itself is unchanged and stays masked; the log is a separate destination, never a
  reason to unmask.)*
- **FR-071** — Traces MUST correlate one turn end-to-end (API → graph → tool → LLM) under a single
  trace, with `session_id`(=`thread_id`) and `user_id` set on the outermost invocation so they
  propagate to child spans.
- **FR-072** — Every side-effecting tool call MUST be audit-logged with the acting identities
  (`sub`=user, `act`=agent), arguments, result, and correlation ids, into both the trace backend and
  the backend logs.
- **FR-073** — Prompts MUST be centrally managed and versioned (graduating to a prompt registry); a
  golden-conversation eval set MUST run on prompt/tool changes. *(graduates later)*
- **FR-074** — Per-tool feature flags MUST allow disabling any individual write tool and a global
  read-only mode without redeploy.
- **FR-075** — Per-user and per-agent rate limits MUST bound tool usage, with behavioral circuit
  breakers on anomalous patterns.

### 4.9 Configuration & deployment  *(ADR-0009, ADR-0010, ADR-0011)*

- **FR-080** — Configuration MUST be environment-driven (`CONCIERGE_` prefix), fail-fast on required
  values in non-dev, and expose model-tier profile IDs, backend URL + stub toggle, Redis URL,
  memory DB URL, and tracing keys.
- **FR-081** — The service MUST run as a container on the existing ECS Fargate estate (ARM64), the
  API as one service and the proactive worker as a separate service.
- **FR-082** — The service MUST reach Bedrock via `us.anthropic.*` cross-region inference profiles,
  with prompt caching on the static system-prompt + tool-schema prefix.
- **FR-083** — Autoscaling MUST be driven by a request/concurrency signal (ALB request-count or a
  custom in-flight metric), never CPU utilization; the worker MUST scale on queue backlog.
- **FR-084** — Config/secrets MUST be delivered via Secrets Manager (per-JSON-key) and the task role
  granted Bedrock invoke via the existing toggle.

### 4.10 Concierge text channel (2026-10-29)  *(design in `VOICE.md` §4.5; code `textline/`, `transport/line_conversation.py`)*

Typing and voice are fully independent: one never affects the other. A typed message is its own
HTTPS request with a streamed reply and never touches the WebRTC voice line or the OpenAI realtime
session; voice is unchanged. Both channels write to the same history conversation and reach the
same brain thread. This replaces the 2026-10-29 "type mode" over the voice line (`user_text`),
which is removed: there is one typing path.

- **FR-090** — svc_voice (the 8443 host of `/webrtc/offer`) MUST serve `POST /v1/concierge/messages`,
  `text/event-stream`. Body: `client_message_id` (uuid, required; the idempotency key and the client
  message's history id), `conversation_id` (uuid or null = new), `resume` (bool), exactly one of
  `text` (1…2,000 Unicode scalars after trim) or `confirm` `{hold_id, confirmed}` (needs a
  `conversation_id`), and `shown_hold_id` (the text-origin card on screen, or null). Refusals
  before the stream are JSON `{"code","detail"}`: 400 `bad_request`, 401 `unauthorized`, 404
  `conversation_not_found`, 409 `busy` (a turn for this caller and conversation is running on this
  task), 422 `empty` | `too_long`, 503 `text_disabled` | `auth_unavailable`.
- **FR-091** — The caller MUST be authenticated by their own bearer, checked with squoot_be
  `GET /v1/auth/me` (200 = the account `id` is the caller, cross-checked against the token's own
  `sub`/`uid`; 401/403 = refused), cached by the token's SHA-256 until its `exp` or 5 minutes. An
  expired token is refused without asking. The route MUST NOT ask for a voice permission, take a
  voice lease or touch any WebRTC state.
- **FR-092** — A turn MUST be ONE brain turn (`/v1/chat` through the bridge) with `session_id` =
  the conversation id, `X-Modality: text`, the caller's bearer, the offer's location and timezone
  headers, `X-Call-Id` = conversation id and `X-Turn-Id` = `client_message_id`, bounded at 45 s. A
  typed "yes" is the caller's own words, classified by the brain (INV-005). A tap is
  `confirm={"confirmed", "hold_id"}`.
- **FR-093** — The stream MUST be `accepted {conversation_id, client_message_id, new}` first; then
  `text {text}` deltas (the brain's own words only: a confirmation's `summary` is never sent as
  text, since the card shows it; a re-ask's `assistant_reply` is), `activity {}` for tool activity and
  `action {type, data}` passed on verbatim (the brain's paired `confirm` is consumed); `title
  {conversation_id, title}` at most once, only for a conversation this request created and only when
  the brain titles it within 3 s; and one terminal event: `done {conversation_id,
  client_message_id, reply_message_id}` or `error {code, message, retryable}` with code
  `brain_error` | `timeout` | `busy` | `dropped` | `unauthorized` | `duplicate` | `empty_reply`.
  `hangup` is dropped. An SSE comment `: ping` MUST be sent every 15 s. When `shown_hold_id` is
  given and the turn left no gate or another hold, `action confirm_cleared {hold_id}` takes it down.
- **FR-094** — The turn MUST run in a task of its own: a client that disconnects does not stop it,
  its reply is still recorded, and its events are kept 10 minutes per `(caller,
  client_message_id)`: a retry of a finished message replays them, a retry of one still running is
  `error duplicate`.
- **FR-095** — History (with `CONCIERGE_HISTORY_ENABLED`): the typed message MUST be recorded
  before the brain runs (`role=client`, `message_id = client_message_id`, `session_id` = the
  conversation id's 32 hex), creating a new conversation; 404 answers `conversation_not_found` and
  runs no brain; `created:false` (stored by another task) answers `error duplicate` and runs no
  brain. The reply MUST be recorded after it (`role=concierge`, `message_id = uuid5(NS_TEXT_REPLY,
  client_message_id)`), a tap's reply too (a tap is not a message, INV-004); a turn with no reply
  text records no reply. A turn that asked a booking confirmation MUST then record its card
  (`concierge-chat-history` FR-049), even when the card was its only answer (which is not
  `empty_reply`): `role=concierge`, `text` = the confirm's `summary`, `hold_id`, stamped with the
  reply, `message_id = card_message_id(conversation_id, hold_id)`, the id the voice line's card uses
  too, so a re-ask of the same hold on either channel stores no second card. With `resume`, the
  conversation is read as the caller (404 → `conversation_not_found`; card messages are not seeded,
  FR-055) and seeded into its brain thread first (a no-op on a live thread).
- **FR-096** — One brain thread per conversation (D2): a voice line's brain session id MUST be its
  conversation id (minted at the line's first offer, or the conversation it continues), the id its
  history records into, so a typed and a spoken turn on one conversation share context and gates.
- **FR-097** — Chat boundaries on the voice line (D3): svc_voice MUST take the client messages
  `chat_open {conversation_id | null}` and `chat_close` (the Go gateway's names) and move the line
  to that conversation, or a new one, at the next press, with no redial: the old exchange is
  dropped as a `push_to_talk_cancel` drops it, the realtime vendor session is replaced (seeded with
  the conversation's history, not counted toward the replacement cap) and the press is replayed
  into it, the old conversation's brain session is ended, and history switches once the press is
  over. A boundary naming the conversation the line is on, or leaving a fresh one, moves nothing; a
  conversation that is not the caller's becomes a new one. At the release of the first press in a
  conversation the line minted, the app MUST be sent `server-message {type:
  "conversation_started", conversation_id}`.
- **FR-098** — A card tap that names a hold (`confirm.hold_id`) MUST resume only that hold: when no
  gate is armed or another hold is, the brain resumes nothing and answers `action confirm_cleared
  {hold_id}` then `done`. A tap goes back on the channel its card came from: a text card's over this
  route, a voice card's over the voice line (unchanged). The voice kill switch MUST NOT take the
  text channel down: `/healthz` stays 200 while `CONCIERGE_TEXT_CHANNEL_ENABLED` is on, and
  `/webrtc/offer` still refuses. Push-to-talk is otherwise unchanged. The call flow records
  `text_turn` / `text_turn_end`, `chat_boundary`, `conversation_switched`, `conversation_started` and
  the brain's `confirm_stale` with ids, counts and enums only, never words.

---

## 5. Invariants

- **INV-001 — Identity is never held by the model.** The `Principal` never appears in any prompt,
  model-visible tool argument, or checkpointed state. *(ADR-0004)*
- **INV-002 — Fail closed.** No tool executes without a verified `Principal`. *(ADR-0004)*
- **INV-003 — The agent cannot exceed the user.** The concierge's effective permissions are a
  **subset** of the acting user's own — even for an Owner (no staff/payout/settings access).
  *(ADR-0008)*
- **INV-004 — Authorization is enforced backend-side** on every call from the verified principal,
  independently of the model, the tool wrapper, or tool annotations. *(ADR-0004, ADR-0008)*
- **INV-005 — No unconfirmed side-effects.** Every book/reschedule/cancel/waitlist action is
  preceded by explicit user confirmation, enforced structurally (graph gate) *and* by the backend
  contract (no write without a valid hold). *(ADR-0008)*
- **INV-006 — Side-effects are idempotent.** A retry or checkpoint replay of a side-effecting call
  never produces a duplicate. *(ADR-0008)*
- **INV-007 — Conversation isolation.** State for one conversation is never observable by another;
  isolation is by `thread_id`, not by process. *(ADR-0001)*
- **INV-008 — Tenant isolation.** A principal can only reach data for a business it is a member of,
  and only its own bookings/preferences. *(ADR-0004)*
- **INV-009 — No raw token pass-through.** The user's session token is never forwarded to the
  backend; only an attenuated, audience-restricted token is. *(ADR-0008)*
- **INV-010 — Signature stability across the backend swap.** stub → REST → curated MCP changes the
  `BookingBackend` implementation only; tool signatures, brain, prompts, and evals are unchanged.
  *(ADR-0003, ADR-0007)*
- **INV-011 — One portable brain.** Text and voice front ends drive the identical graph, tools, and
  gate. *(ADR-0001, ADR-0005)*
- **INV-012 — Every side-effect is auditable** with the acting `sub`/`act` and correlation ids.
  *(ADR-0008, ADR-0011)*
- **INV-013 — No payments.** The concierge never touches payment/refund flows; booking is
  pay-at-venue. *(platform D1.7/D2.5, ADR-0008)*
- **INV-014 — The voice stage is transport-only.** It contains no reasoning, no tool access, and no
  identity/permission logic; every security invariant above holds for voice *because* the voice
  stage adds nothing that could violate them. *(ADR-0012)*

---

## 6. The two-phase booking contract (normative detail)

Because it is load-bearing for INV-005/006, the create flow is specified concretely (reschedule/
cancel/waitlist mirror it):

1. **Propose.** The model, having resolved service/provider/staff/time and clash-checked, calls
   `bookings_create_hold(intent…)`. The backend reserves the slot, starts a TTL (~5 min), and returns
   `{hold_id, summary, expires_at}`. No booking exists yet.
2. **Gate.** The graph's gate node **interrupts**: it surfaces `summary` to the user and pauses the
   run (state persisted). Nothing else runs until the user responds.
3. **Confirm.** On explicit `user_confirmed`, the run resumes and calls
   `bookings_confirm_booking(hold_id, idempotency_key)`. The backend validates the hold is
   un-expired and unused, commits the booking, and returns `{booking_ref, status}`. The
   `idempotency_key` (derived from `thread_id`+turn) makes a replay return the same `booking_ref`.
4. **Expiry / decline.** If the hold expires or the user declines, no booking is created; the hold is
   released; the model receives a recoverable error and may re-propose.

**Backend obligations for this to hold:** a hold endpoint with TTL + auto-release; a confirm endpoint
that is idempotent and rejects expired/used holds; and the impossibility of creating a booking
without a valid hold.

---

## 7. Out of scope

- Implementing the P1 graph node bodies, the chat route, the checkpointer, or any real backend call
  (this spec defines behavior; `PHASING.md` sequences the build).
- Building the voice stage (P3 — the stack is **decided**, ADR-0012 / `VOICE.md`; the pipeline,
  `svc_voice` infra, and iOS client work are sequenced, not started) and the TURN-relay decision
  within it.
- Building a backend MCP server or adopting any AgentCore component (condition-gated — ADR-0007/0009).
- Any `squoot_IaC` changes (described in `DEPLOYMENT.md`; applying them is a separate task).
- Payments, multilingual support, general (non-booking) multi-domain agents, and the proactive
  worker's production build (fast-follow).

---

## 8. Assumptions

- **A1** — The iOS app is already authenticated, so the interactive concierge obtains the user's
  identity by the app forwarding the signed-in user's access token; the concierge builds the
  `Principal` from it. *(Because no service/delegated auth exists in the backend today — verified.)*
- **A2** — Booking write scope for the target design is the **full lifecycle** (create/reschedule/
  cancel + waitlist), each confirm-gated. *(User decision, 2026-07-16.)*
- **A3** — The internal structure is a **single brain now, supervisor/multi-agent seams later**;
  a second domain is not built in the first release. *(User decision.)*
- **A4** — The tool boundary is **direct/REST behind the seam now, curated MCP when a second
  consumer appears**, not "all tooling discoverable" from day one. *(User decision + research.)*
- **A5** — Runtime is **ECS Fargate now**, adopting AgentCore components only à-la-carte when they
  beat self-building. *(User decision + research.)*
- **A6** — Learned long-term memory is **structured preference rows** by default; vector memory only
  if semantic recall is measured-needed. *(Platform D1.11 + research.)*

---

## 9. Dependencies & blockers (external tracks)

| # | Dependency | Blocks | Status |
|--:|------------|--------|--------|
| 1 | Backend booking domain (availability, hold/confirm/reschedule/cancel, waitlist tables+endpoints) | P2 real tools; all Tier-1 FRs against real data | **Unbuilt** (design only) |
| 2 | Backend **delegated/service auth** (a minted delegation token: `sub`+`act`+`aud`+scopes) | FR-015 real-mode; any autonomous action | **Specified** ([ADR-0013](adr/0013-concierge-behind-the-backend-delegation-token.md)); concierge-side verification built, **pending Go minting** |
| 3 | Backend **events + push** (slot-freed/waitlist-match stream; push notifications) | FR-052/053 proactive worker | **Does not exist** |
| 4 | Voice-foreground decision (ADR-0005) | FR-061/062 voice modality | **Resolved** → Pipecat cascade (ADR-0012, `VOICE.md`); superseded by OpenAI Realtime (ADR-0014), cascade removed 2026-10-12 |
| 5 | Ingress routing for the chat endpoint | External reachability of the API | **Resolved** → no public ingress; Cloud Map behind squoot_be's `/ai/*` ([ADR-0013](adr/0013-concierge-behind-the-backend-delegation-token.md)) |
| 6 | Request-based autoscaling option on `modules/ecs-service` (module is CPU-based today) | FR-083 | **Net-new IaC** |
| 7 | Two-phase hold/confirm + idempotency **in the endpoint contract** (co-design now) | INV-005/006 with real endpoints | **Design now, build with #1** |
| 8 | WebRTC ingress for `svc_voice` (NLB/public-IP + STUN; TURN-relay decision) | P3 voice build (FR-063/064) | **Net-new IaC** (`DEPLOYMENT.md`) |
| 9 | ~~ElevenLabs account, keys (Secrets Manager), DPA/retention settings~~ | P3 STT/TTS stages (FR-067/069) | **Withdrawn 2026-10-12** — the cascade and ElevenLabs are removed; voice runs on OpenAI Realtime (ADR-0014), key `CONCIERGE_REALTIME_API_KEY`, DPA OpenAI's |
| 10 | iOS: adopt the Pipecat client SDK (RTVI + SmallWebRTC) — re-point WP2.8 from the LiveKit SDK | P3 client work (FR-061/064) | **Cross-track (iOS)** |

---

## 10. Success criteria

- **SC-001** — Against stubs, a user can complete the canonical flow end-to-end in text: request →
  availability check → alternative/waitlist offer → clash check → explicit confirmation → a
  confirmation naming service, business, day and time, with the booking reference in the app, not
  in the reply (`concierge-real-booking-writes` FR-019). *(US1–US5, FR-001…FR-038)*
- **SC-002** — A tool invoked without a verified principal is refused; a request naming another
  user's booking is refused by the ownership check. *(INV-001/002/008, FR-012/014)*
- **SC-003** — No Tier-1 tool executes before an explicit confirmation, demonstrated structurally
  (removing the prompt's confirm text does not enable an unconfirmed write). *(INV-005, FR-036/038)*
- **SC-004** — Replaying a confirmed booking turn (simulated crash/resume) yields the same booking
  reference, not a duplicate. *(INV-006, FR-028)*
- **SC-005** — Two concurrent conversations never observe each other's state; a restart mid-
  confirmation resumes the correct pending action. *(INV-007, FR-037/041)*
- **SC-006** — Each turn produces a single correlated trace showing the plan, every tool call with
  args, and model I/O, tagged with session and user. **With trace masking active
  (`concierge-pii-egress-controls` FR-001), the args/I/O text is a redaction placeholder rather
  than the original content; the plan — tool call sequence, ordering/nesting, and the
  session/user tags — remains fully present.** *(FR-070/071)*
- **SC-007** — The stub→real swap is exercised by replacing only the `BookingBackend` implementation,
  with the brain/tests unchanged and green. *(INV-010, FR-022)*
- **SC-008** — The service builds and runs as an ARM64 container on the ECS estate, reaches Bedrock
  via a cross-region profile with prompt caching, and scales on a request-based signal. *(FR-081…084)*
- **SC-009** — The full local gate stays green: `ruff`, `ruff format --check`, `mypy` (strict),
  `pytest`.
- **SC-010** — *(P3)* Against stubs, the canonical flow completes end-to-end **by voice** on iOS:
  spoken request → spoken alternatives → spoken or tapped confirmation → a spoken confirmation
  naming service, business, day and time, with the booking reference in the app (never spoken;
  `concierge-real-booking-writes` FR-019) — with
  first audio < ~1s on simple turns, a spoken acknowledgment covering tool-heavy turns, barge-in
  stopping playback, and the same correlated trace as a text turn. *(FR-061…069, INV-014)*

---

## 11. Traceability

| Subsystem | ADRs | Key FRs / INVs |
|-----------|------|----------------|
| Reasoning brain | 0001, 0002 | FR-001…006; INV-011 |
| Identity & authz | 0004, 0008 | FR-010…016; INV-001…004, 008, 009 |
| Tool layer & backend | 0003, 0007, 0008 | FR-020…030; INV-010 |
| Confirm gate & two-phase | 0008 | FR-035…038; INV-005, 006; §6 |
| Sessions/memory/concurrency | 0001, 0006 | FR-040…045; INV-007 |
| Async & proactive worker | 0006 | FR-050…053 |
| Front ends & voice | 0002, 0012 (supersedes 0005) | FR-060…069; INV-011, 014 |
| Concierge text channel & chat boundaries | 0013, 0014 | FR-090…098; INV-004, 005, 011 |
| Observability & governance | 0011, 0008 | FR-070…075; INV-012 |
| Config & deployment | 0009, 0010, 0011 | FR-080…084; INV-013 |
