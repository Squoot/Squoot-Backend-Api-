# Squoot AI Concierge — Architecture & Implementation Plan

> **Repo:** `squoot_AI` (`Orkateq/squoot_AI`). This is the one **Python** service in an
> otherwise all-Go platform (see the [Squoot monorepo](../../squoot/CONVENTIONS.md) and
> [`docs/Project plan/components/01-ai-agent.md`](../../docs/Project%20plan/components/01-ai-agent.md)).
> Status: **scaffolding stage** — architecture decided here; no business logic implemented yet.
>
> **Doc map:** this file = the narrative architecture · [`adr/`](./adr/) = the formal Architecture
> Decision Records (ADR-0001…0012) · [`SPECIFICATION.md`](./SPECIFICATION.md) = testable FR/INV/SC ·
> [`TOOL-CONTRACTS.md`](./TOOL-CONTRACTS.md) = the tool catalog & two-phase contract ·
> [`VOICE.md`](./VOICE.md) = the voice-stage design ·
> [`PHASING.md`](./PHASING.md) = sequencing · [`DEPLOYMENT.md`](./DEPLOYMENT.md) = AWS embedding.

The concierge is the product differentiator: a **voice-and-text booking assistant** embedded in
the iOS client. A user can *talk or type* — "book me a haircut with Geoffrey Friday at 2pm" — and
the agent **discovers providers, checks availability, books, reschedules, cancels, and manages a
waitlist** by calling real backend actions, then **answers back in text and/or voice**.

![High-level architecture of the AI concierge](./diagrams/ai-architecture.svg)

> Rendered from [`diagrams/ai-architecture.svg`](./diagrams/ai-architecture.svg) (PNG export
> alongside). Companion image: [`diagrams/voice-latency.svg`](./diagrams/voice-latency.svg) — the
> voice pipeline and its latency budget (embedded in `VOICE.md §5`).

---

## 1. Design decisions (this repo's stance on the two conflicting plan docs)

The planning docs contain **two divergent architectures** for the voice agent. This repo resolves
them as follows (see [§8 Decision log](#8-decision-log) for the full rationale):

| Concern | **Decision for `squoot_AI`** | Sources reconciled |
|---|---|---|
| **Reasoning brain** | **LangGraph** stateful graph (`langchain`, `langchain-aws`, `langchain-mcp-adapters`) | `voice-agent-architecture.md` + user direction |
| **Brain model** | **Claude on AWS Bedrock** (`ChatBedrock`), tiered (fast default → escalate) | DECISIONS D1.3/D1.5 |
| **Tools** | **User-scoped tools**, phase-1 in-process, phase-2 behind an **MCP** boundary | DECISIONS D1.0/D5.8 |
| **Text modality** | **Text chat calls the brain directly** — proven first (milestone M-AI1) | components/01 §4 |
| **Voice modality** | A **separate Pipecat I/O stage** (OpenAI Realtime over WebRTC to iOS) owns the conversation and delegates every booking turn to the same brain via the internal chat contract — **decided** ([ADR-0014](./adr/0014-realtime-fast-agent-front.md), superseding [ADR-0012](./adr/0012-voice-stage-pipecat-cascade.md)'s STT→brain→TTS cascade, removed 2026-10-12; §7) | supersedes DECISIONS D1.1/D1.13 foreground tech |
| **Observability / evals / prompts** | **Langfuse Cloud** (SaaS) via OTel; dual-export to CloudWatch GenAI ([ADR-0011](./adr/0011-observability-langfuse-cloud.md)) | DECISIONS D1.4/D4.3 |
| **Turn / session state** | **Redis** | TECH_STACK §1 |
| **Learned memory** | **Postgres** (JSONB), pgvector only if semantic recall is measured-needed | DECISIONS D1.11 |

### The key reconciliation: one portable brain, a pluggable voice layer

The `LangGraph`-vs-`LiveKit Agents` conflict is **not** a real either/or. LangGraph is the *brain*;
the voice layer is a *front end* (now decided: a Pipecat stage around OpenAI Realtime — §7,
ADR-0014; the earlier Pipecat cascade of ADR-0012 was removed 2026-10-12). This repo builds
**one portable LangGraph reasoning graph** and exposes it through **two front ends**:

```
                         ┌──────────────────────────────────────────┐
   iOS text chat  ─────► │  Text API (FastAPI)                        │
   (HTTP/SSE)            │        │                                   │
                         │        ▼                                   │
                         │   ┌─────────────────────────────────────┐ │
   iOS voice     ─────►  │   │  LangGraph brain (the portable core) │ │
   (Pipecat stage:       │   │   nodes → ChatBedrock (Claude)       │ │
    STT→brain→TTS,       │   │   tools → user-scoped capabilities   │ │
    P3, §7)       ─────► │   │          (phase-1 in-proc → MCP)     │ │
                         │   └─────────────────────────────────────┘ │
                         │        │  OTel spans → Langfuse            │
                         └────────┼──────────────────────────────────┘
                                  ▼
                       Backend capabilities (booking, availability,
                       discovery, waitlist) — STUBBED today (§4)
```

This honors the user's LangGraph direction, keeps the locked iOS **action-protocol** contract
(`show_provider`/`show_slot`/`confirm_booking`) intact across both front ends, and
**de-risks by proving the brain in text before building the voice stage** (the stack for which is
now decided — §7).

---

## 2. The end-to-end flow we are building toward (the "Geoffrey" booking)

The canonical flow, reduced to brain + tool steps:

1. **User:** "Book a haircut with Geoffrey at my salon, Friday around 2pm."
2. **Brain** resolves context (which salon = user's usual, from memory), calls
   `search_providers` / `get_business_info` to confirm the salon + that Geoffrey is bookable.
3. **Brain** calls `get_availability(service=haircut, staff=Geoffrey, date=Fri, window≈2pm)`.
4. Slot free → **Brain** cross-checks the user's own calendar (their other bookings) for clashes.
5. Slot **not** free → **Brain** offers the nearest alternatives (next slot that day / next day)
   **and/or** offers to `join_waitlist` for the 2pm slot ("I'll notify you if it opens").
6. **Confirm-before-act** (D1.8): the brain states the exact booking and waits for `user_confirmed`.
7. **Brain** calls `create_booking(...)` → returns a `booking_ref`. Flow ends when the booking is
   scheduled (a real side-effect via the tool/MCP layer).

The proactive variant (a freed waitlist slot → the agent reaches out to book it) is the **flagship
demo** but is **beyond locked MVP** and gated on an iOS always-listening feasibility check — see
[`docs/Meetings/2026-06-24_plan-deltas.md`](../../docs/Meetings/2026-06-24_plan-deltas.md). We
design the waitlist tools so this is a later addition, not a rewrite.

---

## 3. Service layout

```
squoot_AI/
├── docs/
│   ├── ARCHITECTURE.md          # this file
│   ├── SPECIFICATION.md         # testable FR/INV/SC spec
│   ├── TOOL-CONTRACTS.md        # the capability/tool contracts (the backend seam)
│   ├── VOICE.md                 # the voice-stage design (Pipecat + OpenAI Realtime — ADR-0014)
│   ├── VOICE-REALTIME.md        # the realtime front's design analysis (ADR-0014)
│   ├── PHASING.md               # milestones, scope tiers, sequencing vs backend
│   ├── DEPLOYMENT.md            # AWS embedding (squoot_IaC)
│   └── adr/                     # ADR-0001…0014
├── src/concierge/
│   ├── api/                     # FastAPI text-chat entrypoint (SSE streaming) + health
│   ├── brain/                   # LangGraph graph: state, nodes, model wiring, prompts
│   ├── tools/                   # capability functions + tool wrappers (STUBBED backend today)
│   ├── worker/                 # proactive background runtime seam (waitlist watcher, §6c)
│   ├── transport/              # voice stage: Pipecat pipeline + brain bridge (built P3, §7)
│   ├── memory/                  # session (Redis) + learned prefs (Postgres) stores
│   ├── observability/          # Langfuse/OTel setup, per-turn tracing
│   └── config/                 # env config (fail-fast), model tiers, secrets wiring
├── tests/{unit,integration}/
├── pyproject.toml              # uv/PEP 621; Python 3.12
├── Dockerfile                  # ARM64, matches ECS Fargate (IaC svc pattern)
└── .github/workflows/ci.yml    # lint (ruff) · type (mypy) · test (pytest)
```

### Component responsibilities

- **`brain/`** — the LangGraph `StateGraph`: conversation state (messages, resolved slots, any
  pending confirmation — but **not** the verified `Principal`, which travels out-of-band in the
  `RunnableConfig` so it is never model-visible or checkpointed), nodes that call `ChatBedrock`, the
  tool-calling loop, the **always-confirm gate** before any side-effecting tool, and
  clarification/slot-filling. A `trim` node at the entry point bounds the history each turn
  (`brain/context.py`) so a long-lived session cannot grow the prompt or the Redis checkpoint
  without limit.
- **`tools/`** — the **capability layer**. Each capability is *real logic that takes a verified
  `principal` and enforces scoping*; each tool is a *thin wrapper that reads the principal
  out-of-band (never an LLM argument)*. Today the capabilities call **stubs** shaped like the
  eventual backend (see §4). This split makes the phase-2 MCP swap a wrapper change, not a rewrite.
- **`memory/`** — Redis for turn/session state; Postgres JSONB for learned prefs (favourite venues,
  usual service, preferred staff/times) with user data-rights (view/edit/delete).
- **`observability/`** — every turn is a trace: transcript, model I/O, **every tool call + args**,
  latency breakdown, tokens/cost → Langfuse. This feeds the Admin AI-Ops view (backend component 4).
- **`worker/`** — the **proactive background runtime** (§6c): consumes backend events off a queue,
  loads the affected user's `Principal` by `user_id`, runs the *same* brain headlessly, and pushes a
  rebook offer. Separate runtime from `api/`: Lambda on SQS `agent-jobs` ([ADR-0015](./adr/0015-proactive-worker-on-lambda.md)).
  Seam-only today; Go push exists, Go booking events and the routine token do not yet.
- **`transport/`** — the voice stage (§7, [ADR-0014](./adr/0014-realtime-fast-agent-front.md)):
  a Pipecat pipeline around OpenAI Realtime (`pipeline.py::realtime_stages`, the only one since the
  ADR-0012 cascade was removed 2026-10-12), whose two tools (`delegation.py`, `gate_answer.py`)
  reach the brain over `bridge.py`; deployed as its own service. **Built and running on dev**
  (push-to-talk, barge-in, credential binding and refresh, vendor-session rotation, telemetry).
- **`api/`** — FastAPI: `POST /v1/chat` (SSE stream of tokens + structured action results),
  `GET /healthz`. This is the text concierge (M-AI1). Streams the brain run so turns never block (§6b).

---

## 4. The backend gap and how we handle it (STUBS)

**Corrected 2026-09-14 (`concierge-real-backend-access`):** the read routes below answer 200 on
the running backend and are wired via `tools/backend_http.py:HttpBackend`; the constraint that
remains is real, but it is narrower than "the booking domain does not exist" — see the mapping
table for exactly what is live.

**Still true:** the **write** side — create/reschedule/cancel a booking, join a waitlist — commits
in one phase in `squoot_be`'s production code, with no hold and no idempotency concept, so a
two-phase contract cannot be honestly implemented against it yet (ADR-0008: inventing one on this
side would put the confirmation guarantee in the process most likely to be compromised). The
availability read has no client-facing slots route (`internal/search/availability/` is a projector
with no HTTP surface) — only auth, search, one public business read
(`GET /v1/marketplace/businesses/{id}`), `GET /v1/me/appointments`, the category taxonomy, and
customer CRM are callable today for what this feature needed.

**Decision: real reads, stub/mock writes and availability, contracts modeled on `schema.dbml`.**
Each capability whose route doesn't exist yet returns realistic fake data shaped like the eventual
entity (e.g. `create_booking`/`confirm_hold` raise `BackendError` rather than inventing a synthetic
`booking_ref`; `get_availability` returns free slots derived from a fake shift grid). When a
write/availability endpoint lands, the stub implementation swaps for a real HTTP call — **the tool
signatures and the brain do not change.** See [`TOOL-CONTRACTS.md`](./TOOL-CONTRACTS.md) for each
contract and its concrete tool→endpoint mapping.

### Auth / the scoped Principal

The backend has **user-JWT auth only — no service-account/API-key mechanism yet.** A client JWT is
scoped to one `mode` (client OR business) and carries `businesses[]` (with `staff_role`) only in
business mode. The concierge acts on behalf of a **signed-in user**, so it must be handed that
user's scoped token/principal from the session — the LLM never holds identity. Our `Principal`
(user id + role + scopes + business memberships) travels **out-of-band** in `RunnableConfig` now,
sourced from an OAuth token later (phase-2). RBAC + per-customer data scoping is enforced in the
capability layer keyed on the verified principal — a tricked model still can't reach another user's
data. **Open item for the backend:** a mechanism for the concierge to obtain a user-scoped token.

---

## 5. Observability, evals & governance (not optional)

- **Trace every turn** to **Langfuse Cloud** (SaaS, reached over NAT — there is **no** self-hosted
  Langfuse / OTel collector in the VPC; [ADR-0011](./adr/0011-observability-langfuse-cloud.md)):
  transcript, the model's plan, which tools it called with what args, results, latency per stage,
  tokens, cost. This is how "why did it book the wrong time" is debuggable. Instrument via OTel/ADOT
  so the same spans **dual-export to CloudWatch GenAI observability** when ops dashboards are wanted.
- **Correlation:** `session_id == thread_id` → Langfuse `sessionId`; one `trace_id` per turn with
  child spans for graph/tools/LLM. Set session/user metadata on the **outermost** invocation (it is
  not back-filled otherwise), so it propagates to every child observation.
- **Trace ↔ call flow.** A `/v1/chat` turn's trace also carries the turn's `call_id` and
  `turn_id` (the §5a ids) as trace metadata on its root, and as observation metadata on every span
  under it. The brain's `turn_end` names the trace back as `trace_id`, on its conversation-log
  record and its app-log line, when tracing is on (`observability.TurnTrace`). So a CloudWatch turn
  finds its trace by `trace_id`, and a trace finds its CloudWatch turn by `turn_id`. A voice
  `text_turn_end` or `brain_turn_end` joins the brain's `turn_end` on `turn_id`. The voice service
  runs no graph and so has no trace of its own.
- **How a hold settled, in the trace.** Each `hold_committed`, `hold_released`,
  `hold_commit_refused` and `hold_outcome_unknown` call-flow step is also written as a
  `hold_outcome` event under the run that settled the hold (normally the `confirm` span of the turn
  that answered the gate). Its metadata: `hold_id`, `status` (`committed`, `released`, `refused` or
  `outcome_unknown`), and depending on the kind, `booking_status`, `release_ok`, or the refusal's
  `reason` class and `code`. A refused commit is followed by its release, as in the call flow.
  The masking hook lets these keys through, plus `call_id`/`turn_id`, only as ids or closed
  enums. Any other value under them, and every other metadata key, is still redacted
  (`observability/masking.py`).
- **Eval harness (phase-2):** a golden conversation set with assertions (right tool, right slots,
  booking actually created) runs on every prompt/tool change; prompts are **versioned** in Langfuse.
  Beside Bedrock and the keyed providers (`CONCIERGE_MODEL_PROVIDER_FAST/DEEP`), the eval can run
  the brain on **`claude_cli`**: Claude through the local Claude Code CLI on the owner's
  subscription, tool calling done in the prompt (`brain/claude_cli_model.py`). **Local eval/dev
  only** — settings refuse it outside dev, and no deployed service runs a CLI
  ([`src/concierge/evals/README.md`](../src/concierge/evals/README.md)).
- **Govern the data:** voice + transcripts + stored preferences are PII — retention, consent,
  delete; Bedrock model-invocation logging only after a PII decision (it logs prompts verbatim);
  confirm Bedrock's no-train guarantee; side-effects always confirmed before execution. The
  verbatim conversation is written to exactly one place, the **conversation log** — a dedicated,
  KMS-encrypted CloudWatch Logs group with 30-day retention and its own access policy, off unless
  configured (`concierge-pii-egress-controls` FR-014–FR-020) — never to application logs or an
  unmasked trace.

### 5a. Following one voice call — the call flow

Every step of a voice call is logged, in order, by both services (`observability/call_flow.py`).
A step is one `ConversationRecorder.flow` call, and it goes to two places:

- **The conversation log** (`/squoot-dev/concierge/conversations` on dev), as a full schema-v1
  record when the log is on. The CloudWatch event time is the step's own time (stamped where it
  happened, not when it was flushed), so `@timestamp` orders the call.
- **The service's own log group** (`/ecs/squoot-dev/voice`, `/ecs/squoot-dev/agents`), always, as
  one line on the `concierge.call_flow` logger:
  `INFO:concierge.call_flow:call_flow event=press service=voice call_id=… seq=12 bot_speaking=true`.
  This line holds only ids, counts and enums. A field whose value is not shaped like an id (for
  example a sentence) is left off it, so no caller or bot words reach the application log
  (FR-018).

**Ids.** `call_id` is the voice connection's id as Pipecat names it, `SmallWebRTCConnection#<n>-<hex>`
(the `voice offer` line shows it too). Every brain turn is sent it as `X-Call-Id`, along with a
fresh `X-Turn-Id`. The brain stamps both on every record of
that turn, including its `user_turn`, `tool_call` and `tool_result`. A text turn sends neither, so
its session id stands in for the call and the brain makes its own turn id. `seq` counts one call's
records within one process. `@timestamp` orders across the two services, and `seq` breaks ties
within a service. The voice `session_start` record carries `lease_id`, the id that `session.py`
and the delegation's app-log lines print as `voice_session_id`.

**Catalog.** Hold ids appear only on the brain's steps, as the brain's application log already
printed them. Words never appear in any step's application log line: a transcript is reported by
its length (`chars`). The conversation log's copy of `reply_spoken` and `reply_heard` carries the
words as well, as its `assistant_turn` does.

| Service | Event | Fields | What it proves |
| --- | --- | --- | --- |
| voice | `session_start` / `session_end` | `lease_id`, `pipeline` / `reason`, `media_connected`, `caller_hung_up`, `restarts` | The call began, and how it ended (`restarts` = accepted restart offers that replaced its media path, 0 if never): `client_closed` (hangup), `duration_cap`, `error`, `lease_lost`, `replaced`. `media_connected=false` means it never connected, e.g. the connect timeout. |
| voice | `press` / `release` / `cancel` | `bot_speaking` / `held_ms`, `audio_ms`, `committed` / `bot_speaking` | The push-to-talk control. `committed=false` is a tap too short to commit. |
| voice | `barge_in` | `played_ms` | The press cut the bot off after `played_ms` of its utterance. |
| voice | `bot_speech_start` / `bot_speech_end` | `played_ms`, `interrupted` | One stretch of bot audio, and whether a press cut it. |
| voice | `caller_transcript` | `chars`, `late`, `stale` | The caller's transcript arrived. `late`: after the gate answer gave up waiting. `stale`: from an earlier turn, so dropped. |
| voice | `caller_transcript_failed` | `stale` | The vendor could not transcribe a caller turn, so no transcript will come. `stale`: not the current turn. |
| voice | `gate_asked` | `new_gate`, `states_action` | A brain result handed to the agent asks a gate. |
| voice | `gate_question_stalled` | | The bot stopped mid-question while the vendor was still generating it: a stall, not the question's end. |
| voice | `gate_question_cut` / `gate_heard_in_full` | | The gate's question was cut by a barge-in, or played to the end. |
| voice | `restate_waived` | `reason` | A barge-in was not reported because the question had already been heard in full. |
| voice | `caller_hold_expired` | `held_ms` | A press had no release by the delegation timeout, so it was let go: waiting results are spoken, and it counts as a new turn, so a gate answer still waiting moves on. |
| voice | `gate_answer` | `outcome`, `previous_turn_interrupted`, `waited_ms`, `paraphrased` | `submitted` (sent to the brain), `no_transcript` or `transcription_failed` (asked again), `moved_on` (the caller started a new turn, cancelled, or held a press with no release), or `credential_expired`. |
| voice | `tool_start` / `tool_end` | `tool`, `tool_call_id` / `duration_ms`, `outcome` | One `ask_the_concierge` or `submit_gate_answer` call: `ok`, `empty`, `timeout`, `dropped`, `cancelled`, `credential_expired`, `empty_request`, `no_transcript`, `transcription_failed`, or `moved_on`. |
| voice | `brain_turn_start` / `brain_turn_end` | `turn_id`, `tool_call_id`, `kind`, `previous_turn_interrupted`, `delegated`, `caller_words`, `caller_words_chars` / `outcome`, `duration_ms`, `gate_asked`, `hangup` | One `/v1/chat` turn: `done`, `error`, `dropped`, or `cancelled`. `caller_words` says whether a delegation sent the caller's own transcript beside the agent's request, and `caller_words_chars` how long it was; `false` means it went as the agent's words alone (no transcript in time, or none). |
| voice | `reply_played` | `turn_id`, `received_chars`, `heard_chars`, `completed` | How much of that turn's reply the caller heard. Short of `received_chars`, or not `completed`, and it is reported on the next brain turn as `X-Replies-Heard`. |
| agents | `turn_start` / `turn_end` | `modality`, `kind`, `previous_turn_interrupted`, `voice_greeted`, `delegated`, `caller_words`, `caller_words_chars` / `outcome`, `duration_ms`, `gate_armed`, `hangup`, `trace_id` | The brain's side of the same turn, joined on `turn_id`. `trace_id` is the turn's Langfuse trace, present only with tracing on and only once the run has opened a trace. `outcome` is `done`, `error`, `cancelled` (the client left mid-run; the run carries on and its steps keep logging), `not_started` (the client left while the turn waited for the thread's previous run, so it never ran), or `busy` (that wait gave up). |
| agents | `session_end` | `gate_armed` | The voice stage said the call ended (`/v1/session/end`). With a gate armed, its `gate_verdict` and `hold_released` follow. |
| agents | `gate_restated` | `reason`, `hold_id` | The gate was re-stated rather than answered, because the previous turn was interrupted. |
| agents | `gate_verdict` | `verdict`, `via`, `hold_id` | The answer resumed the gate as `yes`, `no` or `unclear`, by `words` or `tap`, or as `no` via `session_end`. |
| agents | `hold_declined` | `hold_id` | A "no" declined the hold. |
| agents | `tool_start` / `tool_end` | `tool`, `tool_call_id` / `duration_ms`, `outcome` | Each brain tool run: `ok`, `refused` (a hold tool that proposed nothing), or `error`. |
| agents | `schedule_check` | `mode`, `verdict` | The clash check: `mode` is `proposal`, `span`, `time` or `scan`; `verdict` is `clash`, `no_clash`, `unchecked` or `refused`. |
| agents | `hold_proposed` | `hold_id`, `action`, `tool_call_id` | A hold exists, awaiting the caller's yes. |
| agents | `gate_asked` | `hold_id`, `reask` | The turn ended at the gate. `reask=true` means the same hold was asked again. |
| agents | `hold_committed` | `hold_id`, `status` | The booking was written. |
| agents | `hold_outcome_unknown` | `hold_id` | The commit got no answer. The hold may be a booking, so it is not released. |
| agents | `hold_commit_refused` | `hold_id`, `reason` | The commit was refused: `expired`, `refused`, `disabled`, or `error`. |
| agents | `hold_released` | `hold_id`, `ok` | The hold was freed after a decline, a refusal, or the unclear cap. |
| agents | `reply_spoken` | `generated_chars`, `spoken_chars` | A voice reply was kept in the history as the text sent to be spoken, not as the model wrote it. |
| agents | `reply_heard` | `reply_turn_id`, `spoken_chars`, `heard_chars` | An earlier reply was cut to what the caller heard of it, joined on the voice `reply_played` by `reply_turn_id`. |

**Reconstruct one call.** Find the call id in a voice `session_start` line, then run either query.

From the conversation log (full records), over `/squoot-dev/concierge/conversations`:

```
fields @timestamp, service, seq, event, turn_id, tool, tool_call_id, outcome, verdict, hold_id, reason, previous_turn_interrupted, played_ms, chars, text
| filter call_id = "SmallWebRTCConnection#<n>-<hex>"
| sort @timestamp asc
| limit 1000
```

From the application logs (always on, no words), over `/ecs/squoot-dev/voice` and
`/ecs/squoot-dev/agents` together:

```
fields @timestamp, @logStream
| filter @message like "call_flow event="
| parse @message /call_flow event=(?<event>\S+) service=(?<service>\S+) call_id=(?<call_id>\S+) seq=(?<seq>\d+)(?<detail>.*)/
| filter call_id = "SmallWebRTCConnection#<n>-<hex>"
| sort @timestamp asc
| display @timestamp, service, seq, event, detail
| limit 1000
```

A booking that was cut and then confirmed reads as follows. `press bot_speaking=true` is followed
by `barge_in`, then `gate_question_cut`. The next `gate_answer` has
`previous_turn_interrupted=true`, and the brain answers it with `gate_restated`. After that comes
`gate_heard_in_full`, then a `gate_answer` with `previous_turn_interrupted=false`, then
`gate_verdict verdict=yes`, then `hold_committed`. The test
`tests/unit/test_call_flow_log.py` drives exactly this call through the real pipeline and brain.

---

## 6. Asynchronous by design (three layers)

"Asynchronous" for this service means three distinct things, at three different scopes. All three
are architectural requirements; the first two need building, the third is already true.

### 6a. Non-blocking I/O — *done*

The whole service is `async`/`await` (FastAPI handlers, tool wrappers, graph nodes, the backend
seam are all `async def`). One process serves many concurrent conversations without thread-blocking;
model calls and tool I/O yield the event loop. This is a property of the code as written, not a
future phase.

### 6b. Long-running turns — streamed, never blocking (P1)

A single turn can take seconds: the model plans, calls several tools (discovery → availability →
clash-check), maybe escalates to the deep tier. The turn must stay responsive rather than return one
late blob.

- **`POST /v1/chat` streams over SSE** — tokens, then a tool-activity marker, then more tokens, then
  the structured **action results** (`show_slot`, `confirm_booking`) the iOS client renders as cards.
  We stream the LangGraph run with `graph.astream(stream_mode=["messages", "updates"])`; the same
  event stream is what the voice foreground consumes (§7). Note that a pass's text is **buffered and
  released at the agent-pass boundary**, not emitted per token — see `api/__init__.py:513-519` for
  why (emitting on arrival is unrecoverable once it reaches TTS).
- **Independent tool calls in a turn run concurrently** (`asyncio.gather`) — e.g. availability for
  two candidate salons at once — bounded so we don't stampede the backend.
- **Confirm-before-act is a pause, not a block:** the `gate` node interrupts the run and returns
  control to the user; the turn ends cleanly and resumes on the next request (see 6d).

### 6c. Proactive / background work — the proactive worker (worker/, [ADR-0015](./adr/0015-proactive-worker-on-lambda.md))

The concierge must do work when the user is **not** in a conversation: notice a user is due to
rebook, or that an earlier slot opened at their usual place, and **offer it**. This is a *separate
runtime* from the request path, not a longer request. The decision record is
[ADR-0015](./adr/0015-proactive-worker-on-lambda.md); the feature is
`_spec/features/concierge-agent-parity/` (Phase 2).

```
Go booking event ─► SNS order-events / user-events ─┐
EventBridge Scheduler ("user X, routine, at T") ────┴─► SQS agent-jobs ─(3 fails)─► DLQ ─► alarm
                                                            │
                                                            ▼
                                  Lambda concierge-worker (same image, routine mode)
                                    cheap checks (no model) → routine token from Go (read-only)
                                    → SAME brain, read tools only → verifier
                                    → suggestion in Redis (with expiry) → Go push route → APNs
                                                            │ tap
                                                            ▼
                                  normal /v1/chat turn with the suggestion id
                                    → hold → explicit yes → confirm (unchanged gate)
```

Key properties:

- **Triggered by events and schedules.** Go publishes booking events to SNS; EventBridge Scheduler
  sets one-time wake-ups. Both land on the existing `agent-jobs` queue.
- **Runs on Lambda**, not an ECS task (ADR-0015 amends ADR-0009 for the worker). Jobs are short and
  bursty; Lambda costs nothing idle. The idle ECS `svc_workers` service is the fallback and runs the
  same code.
- **Same brain, read-only.** The worker drives the same graph in routine mode. Its catalog has no
  `hold_*` and no calendar write, and its Go token can only read.
- **Per `user_id`, out-of-band.** The job carries only a user id. Go turns it into a short-lived,
  read-only token for that one user. The model never sees identity.
- **Suggests only.** A run ends with zero or one suggestion. It never holds or books. The tap opens a
  normal live turn, where booking goes through the usual confirm gate (ADR-0008).
- **Delivery uses Go's push.** `squoot_be` has a durable APNs push queue with retries
  (`internal/realtime/push_queue.go`). The push carries a short message and the suggestion id only.

What is still missing: Go does not publish booking events to SNS yet, and has no routine-token or
suggestion-push route. Those are companion work, drafted in
`_spec/features/concierge-agent-parity/companions/`. Until they land, the worker is built and tested
against the stub backend and a local queue.

### 6d. Durable, resumable sessions (P1 seam → P2)

Turn state (messages, `pending_confirmation`) lives in Redis via a **LangGraph checkpointer** keyed
by `session_id`. A conversation can pause at the confirm gate, survive a process restart or the user
leaving, and resume — which is exactly what 6b's gate-pause and 6c's tap-to-resume both rely on.

---

## 7. Voice stage — decided: a Pipecat stage around OpenAI Realtime

**The pick is made** ([ADR-0014](./adr/0014-realtime-fast-agent-front.md); full design in
[`VOICE.md`](./VOICE.md) and [`VOICE-REALTIME.md`](./VOICE-REALTIME.md)): the voice foreground is a
**Pipecat pipeline around OpenAI Realtime, running as its own service** (`svc_voice`, third
entrypoint of this repo in `transport/`). The realtime agent owns the conversation; the brain keeps
the work. The agent holds no booking tool, no committing tool and no identity logic (INV-014): its
only two tools drive the brain through the same internal `POST /v1/chat` SSE contract the text
client uses, so it is a *front end*, not a second tool consumer (ADR-0007's MCP trigger does not
fire).

> **History:** the first voice stage was ADR-0012's Pipecat cascade (Silero VAD → ElevenLabs Scribe
> v2 Realtime STT → the brain → ElevenLabs Flash TTS). ADR-0014 (2026-09-03) put the realtime agent in
> front of the brain, selected by a flag; realtime has been the only path in use since 2026-09-30,
> and on 2026-10-12 the cascade, its ElevenLabs vendor and the `CONCIERGE_VOICE_REALTIME_ENABLED`
> flag were removed. ADR-0012 is superseded.

The layer stack (`transport/pipeline.py::realtime_stages`):

- **iOS ↔ service:** WebRTC via **SmallWebRTC** (Pipecat iOS client SDK, RTVI protocol); **Daily
  transport** is the managed drop-in if TURN coverage/global edge needs outgrow self-hosting.
- **Turns:** push-to-talk (`turn_signal.py`) after Silero VAD — the press starts a turn and cuts any
  bot speech (barge-in), the release commits the vendor's audio buffer, and audio outside a hold
  never reaches the vendor.
- **Ears and mouth:** **OpenAI Realtime** — speech in, speech out over one vendor WebSocket, with the
  session replaced silently when the vendor ends it (`realtime.py`). One vendor, no fallback; an
  outage degrades to text.
- **The brain:** `ask_the_concierge` (`delegation.py`) forwards a booking request and voices the
  brain's reply; `submit_gate_answer` (`gate_answer.py`) resumes an armed gate with the caller's
  **verbatim** transcript, never the model's paraphrase, so a spoken "yes" is still classified by the
  **brain's** gate-resume step (the voice stage never interprets meaning). Action cards and tapped
  confirms were the cascade's and went with it.
- **Latency:** the agent speaks at once and holds the floor with its own acks while the brain works;
  `telemetry.py` records each turn's time to first audio.

Sequencing is unchanged: text first (M-AI1), voice built at **P3 (M-AI2)**. The genuinely new
infra is WebRTC ingress (NLB/public-IP + STUN; the **TURN relay** is the open item) — see
`DEPLOYMENT.md`. Cross-track: the iOS WP2.8 spec re-points from the LiveKit client SDK to the
**Pipecat iOS SDK**.

---

## 8. Phasing (summary — full detail in [`PHASING.md`](./PHASING.md))

- **P0 — Scaffolding (this PR):** repo skeleton, config, stub tools, empty graph, CI, docker. No logic.
- **P1 — Text brain + stub tools (M-AI1):** LangGraph graph reasons and calls stub booking tools;
  text chat works end-to-end; always-confirm gate; Langfuse tracing. *Proves brain + actions.*
- **P2 — Real tools / MCP:** swap stubs for the real backend (needs Phases 7–13) behind the MCP
  boundary; user-scoped auth on every tool.
- **P3 — Voice stage (M-AI2):** build the decided Pipecat voice stage (§7): `svc_voice` + WebRTC
  ingress, iOS Pipecat SDK; barge-in; latency budget. Built first as ADR-0012's cascade, then moved
  to OpenAI Realtime (ADR-0014); the cascade was removed 2026-10-12.
- **P4 — Observable/evaluated/governed (M-AI3):** eval harness, prompt registry, guardrails,
  retention. Persistent learned memory graduates here.

---

## 9. Decision log

- **AI-D1 — Brain = LangGraph on Bedrock.** Chosen per user direction and `voice-agent-architecture.md`.
  A LangGraph graph is a portable brain reusable by both text and voice front ends; it supersedes the
  earlier "custom tool-loop inside LiveKit Agents" framing for the *reasoning* layer only.
- **AI-D2 — Prove text before voice.** Milestone M-AI1 (text concierge) is built first; the voice
  foreground is a separable later phase (§6). De-risks the biggest unknown (voice latency) by not
  blocking the brain on it.
- **AI-D3 — Stub the backend.** *(Narrowed by `concierge-real-backend-access`, 2026-09-14: the
  read routes now exist and are wired — see §4.)* Booking **writes** and the availability read
  don't exist yet (Phases 7–13). Their tool contracts stay modeled on `schema.dbml` and stubbed so
  the AI track runs in parallel; swap to real HTTP calls when the front door adds them.
- **AI-D4 — Capability/tool split.** Real logic = capability(principal); tool = thin wrapper reading
  principal out-of-band. Makes the phase-2 MCP swap a wrapper change. (Mirrors the locked security
  invariant: the LLM never holds identity or enforces permissions.)
- **AI-D5 — Voice foreground deferred.** *(Resolved by AI-D9 / ADR-0012, 2026-07-16.)* The pick was
  seamed in `transport/` so the brain could ship first; the seam did its job.
- **AI-D9 — Voice = a separate Pipecat I/O stage ([ADR-0012](./adr/0012-voice-stage-pipecat-cascade.md), supersedes ADR-0005).**
  Pipecat cascade (Silero VAD + smart-turn → ElevenLabs Scribe v2 Realtime STT → the brain via the
  internal SSE chat contract → ElevenLabs Flash TTS), WebRTC (SmallWebRTC; Daily as managed
  fallback) to the Pipecat iOS SDK over RTVI. A pure transport stage — no reasoning/tools/identity
  (INV-014); not a second tool consumer (no ADR-0007 trigger). Speech-to-speech foregrounds
  rejected (they replace the brain — ADR-0005's constraint). Built at P3; design in `VOICE.md`.
  *(Superseded by ADR-0014 on 2026-10-12, when the cascade was removed: voice is now OpenAI Realtime
  owning the conversation and delegating to the brain — which still routes reasoning and every
  side-effect through the brain's gate, so ADR-0005's constraint holds.)*
- **AI-D6 — Async at three scopes (§6).** (a) Non-blocking I/O — already true (all `async`).
  (b) Long-running turns stream over SSE and run independent tool calls concurrently — P1.
  (c) Proactive background work (waitlist watcher) is a *separate* event-driven runtime (`worker/`)
  running the same brain per `user_id`, handing back to the interactive path to confirm+book — seamed
  now; runtime is Lambda per [ADR-0015](./adr/0015-proactive-worker-on-lambda.md) (2026-12-11).
  Go push exists; Go booking events do not yet. Durable Redis-checkpointed sessions underpin
  both the confirm-gate pause and the tap-to-resume.
- **AI-D7 — Tool boundary: REST behind the seam now, curated MCP later ([ADR-0007](./adr/0007-tool-boundary-rest-now-mcp-later.md)).**
  Reject "backend exposes **all** tooling via **discoverable** MCP" (curation won industry-wide;
  dynamic discovery = attack surface + mutable contract; 1 consumer + ~10 tools fails MCP's
  consumer-count test). Keep in-process tools → a small **versioned, per-audience, agent-facing REST
  surface designed as if it were a curated MCP catalog**. Promote to a real (stateless, OAuth 2.1,
  RFC 8707 audience-validated, scope-filtered) MCP server only when a 2nd consumer/team/ecosystem
  appears. Refines platform D5.8/D1.0 (retains the MCP end-state; refines the *when* and *shape*).
- **AI-D8 — Runtime = ECS Fargate; AgentCore à-la-carte ([ADR-0009](./adr/0009-aws-runtime-ecs-not-agentcore.md)).**
  Keep the LangGraph service on the applied ECS estate (`svc_agents`/`svc_workers`); AgentCore
  Runtime rejected (isolation we don't need, session model fights Redis, IaC churn, lock-in).
  **Autoscaling on a request/concurrency signal, never CPU** (module needs a request-based option).
  Bedrock essentials ([ADR-0010](./adr/0010-bedrock-production-essentials.md)): `us.anthropic.*`
  profiles, prompt caching, Flex/Batch for background, prefer `ChatBedrockConverse`. Adopt AgentCore
  Gateway/Identity/Memory only when their trigger conditions fire.

> **See [`adr/`](./adr/) for the full Architecture Decision Records and
> [`SPECIFICATION.md`](./SPECIFICATION.md) for the testable FR/INV/SC breakdown.**

> **Open items for other tracks:** (1) backend booking Phases 7–13 + a concierge-usable user-scoped
> token mechanism; (2) voice P3 prerequisites — WebRTC ingress for `svc_voice` (NLB/STUN + the TURN
> decision, net-new IaC) and the iOS re-point from the LiveKit SDK to the Pipecat SDK (WP2.8) —
> the *technology* decision itself is closed (AI-D9/ADR-0012); (3) confirm always-on/proactive
> waitlist scope + iOS feasibility (A1/A2 in the 2026-06-24 plan deltas); (4) backend **events**
> (Go publishing booking events to SNS) and a routine token + suggestion push route — prerequisites
> for the proactive `worker/` runtime (AI-D6c, ADR-0015). APNs push itself now exists in Go.
