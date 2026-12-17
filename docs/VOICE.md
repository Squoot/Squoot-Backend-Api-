# Voice Stage — Pipecat Design

> The voice foreground for the concierge: a **separate input/output stage** that gives the iOS
> client ears and a mouth while the LangGraph brain stays the only place that reasons, holds tools,
> and enforces the confirm gate. Decision: [ADR-0014](./adr/0014-realtime-fast-agent-front.md)
> (realtime front), which superseded [ADR-0012](./adr/0012-voice-stage-pipecat-cascade.md)'s cascade
> on 2026-10-12 (ADR-0012 itself superseded the deferral in ADR-0005). Requirements: `SPECIFICATION.md §4.7`. Build phase:
> **P3 / M-AI2** (`PHASING.md`) — this document is the design, not a build report.
>
> **Current state (2026-10-12):** **OpenAI Realtime is the only voice pipeline**
> (`transport/pipeline.py::realtime_stages`, [ADR-0014](./adr/0014-realtime-fast-agent-front.md),
> designed in [`VOICE-REALTIME.md`](./VOICE-REALTIME.md)). The STT/TTS cascade this document was
> first written for — ElevenLabs Scribe v2 Realtime STT → brain-bridge processor → ElevenLabs Flash
> TTS — was removed on 2026-10-12, with its selector `CONCIERGE_VOICE_REALTIME_ENABLED`, the
> `elevenlabs` Pipecat extra and every `CONCIERGE_ELEVENLABS_*` setting. Its second STT vendor and
> failover had already gone on 2026-09-30. §1–§3 below describe the realtime pipeline; where a
> later section still names a cascade stage it is marked as history.

---

## 1. Position in the architecture

Voice owns the **conversation, not the work** (ADR-0014). The realtime agent hears the caller and
speaks back; every booking question goes to the same brain the text client uses, over the same
internal conversation contract. The voice stage holds **no booking tool, no committing tool and no
identity logic** (INV-014): its only two tools forward to the brain, and a write still resolves
only through the brain's gate, on the caller's verbatim words.

```
 iOS (Pipecat client SDK: RTVI + SmallWebRTC transport)
   │  WebRTC: mic audio ▲ agent audio ▼ + RTVI data messages (push-to-talk, credential refresh)
   ▼
 svc_voice — Pipecat pipeline (this repo, transport/, own container & ECS service)
   ├── WebRTC transport (SmallWebRTC; Daily = managed drop-in)
   ├── VAD (Silero) ── push-to-talk turn signal (the release commits the vendor's audio buffer)
   ├── credential refresh (RTVI)
   ├── OpenAI Realtime — speech in, speech out; owns the conversation, holds no committing tool
   │       ├── ask_the_concierge  ── POST /v1/chat (SSE, Cloud Map, user JWT forwarded) ──► svc_agents
   │       └── submit_gate_answer ── the caller's verbatim transcript resumes the gate  ──► svc_agents
   └── WebRTC output (+ fast-lane time-to-first-audio telemetry)
```

One brain deployment serves both modalities; the voice stage is a *client* of the brain's API, not
a second consumer of the tool catalog (so it does **not** fire ADR-0007's MCP trigger).

## 2. Pipeline stages (each independently swappable)

| Stage | Pick | Why / notes |
|---|---|---|
| Client SDK | **Pipecat iOS SDK** (RTVI) | first-party Swift SDK; replaces the LiveKit SDK in the WP2.8 iOS spec |
| Transport | **WebRTC — SmallWebRTC** | adaptive jitter/loss for cellular; self-hosted, no new vendor; `pipecat-client-ios-small-webrtc` pairs client-side. **Daily transport** is the drop-in upgrade when TURN coverage/global edge/call observability outgrow self-hosting |
| VAD | **Silero** (in-pipeline, local) | speech detection while the push-to-talk control is held; per-stream state, not shareable across sessions |
| End of turn | **push-to-talk control signal** *(amended 2026-08-18, was: smart-turn)* | the user's release of the control is authoritative for end-of-turn; smart-turn inference is no longer constructed — see [ADR-0012 Amendment](./adr/0012-voice-stage-pipecat-cascade.md#amendment-2026-08-18--push-to-talk-supersedes-tap-to-start-smart-turn-and-barge-in-dropped) |
| Speech | **OpenAI Realtime** (`CONCIERGE_REALTIME_MODEL`, default `gpt-realtime-2.1`) | speech in and out over one vendor WebSocket; vendor turn detection off, so the push-to-talk release commits the turn. One vendor, **no fallback** — the cascade's ElevenLabs STT and TTS were removed 2026-10-12 |
| Brain delegation | `ask_the_concierge` · `submit_gate_answer` (`transport/delegation.py`, `transport/gate_answer.py`) | the realtime agent's two tools; each posts to the internal `POST /v1/chat` SSE through `transport/bridge.py` (see §3) |
| Wake word | **none** | push-to-talk control *(amended 2026-08-18, was: tap-to-start, platform D1.10)* |
| Language | **English only** | MVP (FR-006); OpenAI Realtime is multilingual when that changes |

## 3. The brain bridge (the load-bearing stage)

![Voice session — how authentication flows](./diagrams/voice-auth-flow.svg)

`transport/bridge.py` drives the same SSE contract the text client uses. Since 2026-10-12 its only
callers are the realtime agent's two tools (the cascade's frame-level `bridge_processor.py` is gone):

- **Turn out:** `ask_the_concierge` sends the agent's request, `submit_gate_answer` the caller's own
  verbatim transcript, each as the user message with the conversation's `session_id` (= graph
  `thread_id`) — the same durable session text uses, so a conversation can move between typing and
  talking (FR-002, FR-041).
- **Stream in:** the brain's reply comes back as the tool result, and the realtime agent voices it.
  The wait is never silent: the realtime service speaks its own opening and wait acks while the
  brain works (`transport/realtime.py`, FR-062). A `confirm` event arms the gate, and its summary
  is what the agent asks the caller (`rtvi.gate_question_text`).
- **Identity:** the session-start handshake is authenticated (the app presents the user's JWT,
  exactly as for text); the voice stage binds the WebRTC session to that credential and forwards it
  per brain turn. The brain resolves the `Principal` as it always does (FR-010/011) — nothing new
  to trust, and the voice stage never mints or holds identity semantics (INV-014).
- **Cancellation:** *(amended 2026-08-18 — barge-in dropped, see [ADR-0012 Amendment](./adr/0012-voice-stage-pipecat-cascade.md#amendment-2026-08-18--push-to-talk-supersedes-tap-to-start-smart-turn-and-barge-in-dropped);
  was: "barge-in closes the in-flight SSE request")* Under push-to-talk the assistant cannot be
  interrupted mid-utterance — the user does not hold the floor while it speaks. A turn still ends
  cleanly if the brain SSE request itself drops (vendor/network failure, not user interruption):
  reads are harmless to abandon, writes sit behind the hold→confirm gate with idempotency keys
  (ADR-0008), and the checkpointer keeps the last consistent turn state.

## 4. Action protocol & the confirm gate over voice

> **Since 2026-10-12 the voice session carries no action cards; since 2026-10-15 it carries the
> confirmation card again.** The cards were the cascade's (`RtviActionProcessor`), and the realtime
> pipeline never had them. On realtime the brain's gate summary is the question the agent speaks,
> and the caller's verbatim spoken answer resumes the gate through `submit_gate_answer`; the brain
> still classifies it, so **the voice stage still never decides what "yes" means**. On dev calls
> #19 and #22 (2026-10-15) no spoken yes was ever transcribed, so `transport/confirm_card.py` sends
> the armed hold's card as an RTVI server message (`confirm_booking`, then `confirm_cleared`), and
> the app's `confirm_tap {hold_id, confirmed}` resumes the gate with `confirm=` through the same
> brain turn — that module's docstring is the wire contract. The two paragraphs below are the
> cascade's design.

> **2026-11-22: D1.15 revised** (`_spec/features/concierge-agent-ui`). The confirmation card is an
> A2UI ConfirmBooking (`{"type":"a2ui","data":{"messages":[…]}}`, surface `confirm-<hold_id>`, hold id
> only), sent once the line has the app's `a2ui_capabilities`; it comes down with `deleteSurface`. The
> app's tap is the client message `a2ui_action`, forwarded to the brain, which alone decides whether it
> books. `confirm_card_shown` stays; `confirm_booking`, `confirm_cleared` and `confirm_tap` are gone.

The locked, versioned action protocol (platform D1.15) is unchanged — it rides **RTVI messages**
instead of a bespoke data channel:

- **Agent → app:** `show_provider` / `show_slot` / `confirm_booking` as RTVI server messages;
  cards deep-link to native iOS screens as designed.
- **App → agent:** `tapped` / `user_confirmed` as RTVI client messages.

At the gate (FR-035…038): the paused run's summary is **spoken** ("…that's a haircut with Geoffrey,
Friday 2 pm — shall I book it?") and the `confirm_booking` card is shown simultaneously. The user
may **tap** (structured `user_confirmed`, as in text) or **answer by voice** — the transcript goes
to the brain, whose constrained gate-resume step classifies confirm/decline. **The voice stage
never decides what "yes" means** (that is reasoning); the gate stays structural and unskippable
either way (FR-065, INV-005).

### 4.1 Push-to-talk turn signal — RTVI contract (added 2026-08-18, `voice-concurrency-control` #21)

**App → agent, two new RTVI client message types, no payload required (`data` is ignored):**

| RTVI client message `type` | Sent when | Effect |
|---|---|---|
| `push_to_talk_start` | The instant the user presses the push-to-talk control down | Marks the start of a user turn |
| `push_to_talk_stop` | The instant the user releases the control | **Authoritative end-of-turn** (FR-015) — the release commits the vendor's audio buffer, which the vendor then transcribes and answers (a hold under 100 ms commits nothing) |

This **replaces** end-of-turn *inference* (smart-turn) — it does not replace or change anything
about how a turn is submitted to the brain once ended. Concretely, for `squoot_ios`:

- Send `push_to_talk_start` the moment the control is pressed, before capturing/streaming any mic
  audio for that turn — do not wait for local VAD or any local speech heuristic; the control press
  itself is the entire signal.
- Stream mic audio (unchanged — still raw WebRTC audio, still continuous while held) for the
  duration of the press.
- Send `push_to_talk_stop` the moment the control is released, even if the user is mid-word — the
  release, not any client-side silence detection, is authoritative. Everything streamed before the
  release is in the committed buffer, so releasing on the last syllable is safe.
- **Do not** send a `push_to_talk_start` while the assistant is speaking expecting to interrupt it
  — **barge-in is not supported** under push-to-talk (ADR-0012 Amendment, A3). The control has no
  effect on in-progress playback; wait for playback to finish (or stop it via whatever the app's
  own explicit "stop playback" affordance is, a client-side concern) before holding the control
  again.
- If the control is released without ever being pressed, or pressed twice without a release
  between (a malformed sequence), no requirement in this spec defines the outcome — send exactly
  one `push_to_talk_start`/`push_to_talk_stop` pair per intended turn.
- Ambient audio sent with **neither** message bracketing it (e.g. mic frames streamed outside a
  held press, if the client ever does that) is guaranteed to never produce a turn (FR-016) — the
  server holds no fallback inference that could pick it up.

No existing RTVI message type, server or client, changes shape. `credential_refresh` (client →
agent) is unaffected and unrelated to this contract. (`tapped` / `user_confirmed` and the action
cards were the cascade's, removed 2026-10-12.)

> **Superseded in part (2026-08-21 and 2026-10-02).** Barge-in IS supported now: a
> `push_to_talk_start` while the assistant speaks cuts playback (`turn_signal.py`). §4.2 adds a third
> message, and §4.3 the credential refresh.

### 4.2 Cancel without hanging up — `push_to_talk_cancel` (added 2026-10-02)

The app holds ONE session from sign-in for as long as it is open, so it can no longer hang up to
stop the bot. It sends a third push-to-talk message instead:

| RTVI client message `type` | Sent when | Effect |
|---|---|---|
| `push_to_talk_cancel` | The voice sheet closes or the app backgrounds — mid-hold, mid-reply, mid-delegation or idle | Abandons the current exchange; the session stays connected |

No payload (`data` is ignored). Server-side, the cancel:

- stops playback and cancels the vendor's in-flight response at once (the same interruption a press
  sends) and drops any audio from that response still arriving afterwards;
- closes the push-to-talk gate and discards whatever was held — no end-of-turn, nothing committed;
- cancels an `ask_the_concierge` delegation still running, so its result is never spoken;
- is a harmless no-op when nothing is happening.

The next `push_to_talk_start` works normally. The client should stop its mic before (or as) it
sends the cancel; audio arriving after it is dropped anyway.

### 4.3 Credential refresh — `credential_refresh` (realtime since 2026-10-02)

| RTVI client message `type` | `data` |
|---|---|
| `credential_refresh` | `{"token": str, "subject": str, "expires_at": number}` |

`token` is the new access token, `subject` the subject the session is already bound to — the access
token's own `sub` claim, verbatim, which is the user id `squoot_be` put in the permission artifact's
`sub` (a different one is refused — INV-003) — and `expires_at` the token's expiry as **POSIX
seconds** (its `exp`
claim, wall clock; not milliseconds, not a duration). Send it before the current token expires; a
malformed or refused refresh is dropped and the current credential stays in force. Until
2026-10-02 the realtime pipeline ignored this message, and the refresh compared `expires_at`
against a monotonic clock, so an accepted refresh never expired locally.

### 4.4 Session lifetime (2026-10-02)

Nothing on the server ends a session for being quiet or long: Pipecat's 300 s idle timeout is off,
the duration cap (`CONCIERGE_VOICE_MAX_SESSION_SECONDS`) is unset by default, and the `squoot_be`
admission lease is renewed every `CONCIERGE_VOICE_LEASE_HEARTBEAT_SECONDS` (30 s) via
`POST /v1/voice/sessions/{id}/heartbeat`. The interval must stay well under `squoot_be`'s
`VOICE_LEASE_TTL` (960 s in dev; its code default is 60 s). A session ends when the peer goes away,
when a heartbeat answers 404 (lease gone — reason `lease_lost`), when the same caller opens a newer
session (reason `replaced`), on an error, or at a deploy: with no cap, the shutdown drain waits its
full `CONCIERGE_VOICE_DRAIN_TIMEOUT_SECONDS` and then ends what is left. `squoot_be` also answers 404
for a route it does not have, so its heartbeat endpoint must be deployed before this service, or
every session ends at its first heartbeat.

**Newest line wins (2026-10-06).** A caller holds one voice slot. When they dial again while holding
it, `squoot_be` evicts their older lease and admits the new one, so one person never has two live
vendor sessions. If the older session runs on the same task, it ends as soon as the newer one starts
(`replaced`); on another task its next heartbeat answers 404 and it ends as `lease_lost`, within one
heartbeat interval. A re-offer on the live connection (`pc_id` in the body) is the same session, not
a newer line.

**The OpenAI Realtime session underneath is replaced, silently (2026-10-03).** OpenAI ends a
Realtime session after 60 minutes (`session_expired`), and Pipecat's service never reconnects — any
vendor error, or the vendor closing the socket, used to leave the bot silent for the rest of the
call. `transport/realtime.py` now opens a replacement vendor session with the same configuration and
seed whenever that happens, and rotates proactively after `CONCIERGE_REALTIME_ROTATE_AFTER_SECONDS`
(3000 s; earlier if the vendor's `expires_at` says so) at the first quiet moment — no hold, the bot
not speaking, no response or function call pending. A hold in progress, a release, a reply that had
not started, and a delegation result for the old session all carry over; the vendor's short-term
memory of the conversation does not (the brain keeps the thread). Attempts back off and are capped;
if the vendor cannot be reached, the voice session ends and the app re-dials.

### 4.5 Typing — the text channel, and chat boundaries on the line (2026-10-29, FR-090…FR-098)

Typing does not use the voice line. A typed message is `POST /v1/concierge/messages` on this same
host (8443), answered as `text/event-stream`; it takes the caller's own bearer (checked with
squoot_be `GET /v1/auth/me`, cached), no voice permission and no lease, and never reaches the
realtime model. `textline/channel.py` is the turn; `docs/SPECIFICATION.md` §4.10 the contract. The
voice kill switch leaves it up (`/healthz` 200 while the text channel is on). The earlier
`user_text` client message on the line is gone.

| SSE event | data |
|---|---|
| `accepted` | `{conversation_id, client_message_id, new}` (always first) |
| `text` | `{text}`, a reply delta; a confirmation's summary is never one (the card shows it), a re-ask's explanation is |
| `activity` | `{}` while a tool runs |
| `action` | `{type, data}`, the brain's action verbatim (`show_provider`, `confirm_booking`, `confirm_cleared`, …) |
| `title` | `{conversation_id, title}`, a new conversation only |
| `done` / `error` | `{conversation_id, client_message_id, reply_message_id}` / `{code, message, retryable}` |

**One brain thread per conversation.** The line's brain session id is its conversation id, so a
typed turn and a spoken turn on one conversation share context and an armed gate.

**Chat boundaries.** The Chats chat uses Home's one line. The app never redials for a chat; it
sends client messages instead (the Go gateway's names):

| RTVI client message `type` | `data` |
|---|---|
| `chat_open` | `{"conversation_id": "<uuid>" \| null}`; sent again once the chat's id is known (`accepted`) |
| `chat_close` | none |

The line moves at the next press, never at the boundary (`transport/line_conversation.py`
explains why): the old exchange is dropped as a cancel drops it, the vendor session is replaced and
seeded with the conversation's history, and the press is replayed into the new one. A conversation
the line started is reported at its first release as `server-message {"type":
"conversation_started", "conversation_id": "<uuid>"}`, so typing continues it. A tap goes back on
the channel its card came from; a tap naming a hold that is not the armed one answers nothing and
is answered with `confirm_cleared`.

## 5. Latency budget (FR-062: < ~1 s to first audio)

![Voice pipeline and latency budget](./diagrams/voice-latency.svg)

> **History (the cascade, removed 2026-10-12).** The diagram and the table below are the cascade's
> four-segment budget. On realtime one vendor goes from the release to first audio, and the brain's
> time sits behind a spoken ack instead of in front of the first word: `transport/telemetry.py`
> records each turn's time to first audio (the fast lane). The restated budget is in
> [`VOICE-REALTIME.md`](./VOICE-REALTIME.md).

| Segment | Target | Lever |
|---|---|---|
| end of speech → final transcript | ~150–300 ms | Scribe v2 Realtime streaming; end-of-turn is the push-to-talk release, not smart-turn inference *(amended 2026-08-18)* |
| brain TTFT | 200–400 ms | fast tier + prompt caching on the static prefix (ADR-0010); in-VPC hop is ~ms |
| first sentence → first audio byte | ~100–200 ms | ElevenLabs Flash over persistent WebSocket |
| playout | ~50–100 ms | WebRTC jitter buffer |

Tool-heavy turns intentionally break the budget for the *final* answer — the spoken ack ("one
moment…") holds the floor instead. Measure per-segment from day one (the trace already carries the
latency breakdown, FR-070); if the summed budget fails in practice, the recorded escape hatch is
importing the graph in-process (ADR-0012, alternatives).

### Reply length is a latency lever, not a style preference

The table above measures time *to* first audio. It says nothing about the segment the user actually
experiences as "how long did that take": playout, which scales with how much the model chose to say.
Reply length is therefore the only lever that moves two segments at once — fewer output tokens means
both less TTS synthesis and less audio to sit through — and it is the cheapest one available.

Two mechanisms, because a prompt alone is a request:

- **A voice-specific system prompt** (`brain/prompts.py`), selected per turn from the modality
  carried out-of-band in the `RunnableConfig`. It asks for at most two short sentences, no lists or
  markdown, spoken-form numbers ("quarter past three", not `15:15`), no identifiers read aloud, and
  one question per turn. It is a strict superset of the text prompt, so no safety rule is traded
  away for brevity.
- ~~A hard cap in the brain stage~~ (`CONCIERGE_VOICE_MAX_SPOKEN_SENTENCES`) — removed 2026-10-12
  with the cascade's brain stage it lived in. On realtime the brain's reply is a tool result the
  realtime model voices, so the prompt is the instrument (`tests/unit/test_voice_output_shape.py`).

The confirm-gate restatement travels as a `confirm` event rather than as reply tokens, so nothing
that shapes the prose can truncate the action the caller is being asked to approve.

## 6. Failure modes & degradation

- **Realtime vendor outage** → the voice session reports a visible error and the app falls back
  to the text concierge (a vendor session that ends on its own is replaced first, §4.4); the brain and text path are untouched (FR-068 — separate deployable,
  separate failure domain).
- **WebRTC can't connect** (hostile NAT, UDP-blocked network) → STUN first; **TURN relay is the
  open infra item** (see `DEPLOYMENT.md`); Daily transport is the managed exit if self-hosted TURN
  isn't worth it.
- **Brain SSE drops mid-turn** → the bridge ends the spoken turn gracefully; the durable session
  (FR-041) means the next utterance resumes the same conversation, including a pending gate.
- **Kill switch:** the voice service can be scaled to zero / feature-flagged off without touching
  text (generalizes FR-074).

## 7. Governance (voice-specific)

- **Raw audio is not persisted** by default — transcripts are the record, and they flow into the
  same trace/PII regime as text (retention, consent, delete — FR-069, ADR-0011). Turning on any
  audio recording is a separate, explicit PII decision.
- Vendor DPAs (OpenAI — the only speech vendor since 2026-10-12) and their retention settings are part of the P3
  checklist; keys live in Secrets Manager like every other credential (FR-084).

## 8. What P3 actually builds (scope of M-AI2)

1. `transport/` Pipecat pipeline + brain bridge (this design), as the third entrypoint; `voice`
   optional dependency group so `api`/`worker` images stay slim.
2. `svc_voice` ECS service + WebRTC ingress (NLB/public-IP + STUN; TURN decision) — net-new IaC
   (`DEPLOYMENT.md`).
3. iOS: Pipecat client SDK integration (RTVI + SmallWebRTC transport), push-to-talk UX *(amended
   2026-08-18, was: tap-to-start)*, card rendering from RTVI messages — re-pointing WP2.8 from the
   LiveKit SDK.
4. ~~Gate-resume classification for spoken confirm/decline in the graph~~ — **not needed.**
   `brain/graph.py::classify_confirmation` already accepts a bare string, `{"text": ...}`, or
   `{"confirmed": bool}` against a conservative ~30-phrase affirmative/negative lexicon (unrecognized
   input re-asks rather than risking a false booking), and is already voice-tested
   (`tests/unit/test_gate.py::test_spoken_yes_commits_identically_to_a_tap`). Voice reuses it
   untouched — changing it is explicitly out of scope for this feature
   (`_spec/features/voice-pipeline/specification.md`, "Changing the brain's existing gate-resume
   classification logic — voice reuses it as-is (FR-008)"). `brain/` is not touched by the voice
   build.
5. Latency instrumentation per §5. *(Amended 2026-08-18 — was: "barge-in verified against SC-010";
   barge-in is dropped under push-to-talk, see [ADR-0012 Amendment](./adr/0012-voice-stage-pipecat-cascade.md#amendment-2026-08-18--push-to-talk-supersedes-tap-to-start-smart-turn-and-barge-in-dropped).)*

## 9. Open items — resolved

All items below were open when this document was written; each is now resolved by the
`voice-pipeline` feature spec. See `_spec/features/voice-pipeline/references.md` ("Open items from
`docs/VOICE.md §9` and how this spec resolves them") for the full resolution table this section
mirrors.

- **TURN**: resolved as STUN-only for MVP, no TURN relay at initial launch
  (`_spec/features/voice-pipeline/references.md` Assumption A1). Revisit from real connect-failure
  rates post-launch.
- **Token expiry mid-call**: resolved — in-session refresh over an RTVI client message is accepted;
  the session gracefully ends if a refresh is missed (FR-010, FR-011).
- **Voice selection/persona**: resolved — a configurable value with one shipped default; the actual
  voice/persona choice is deferred to product/brand ownership, not architecture (FR-016,
  Assumption A5).
- **Latency escape hatch** (import the graph in-process, §5): resolved — a concrete SLO (~1s p50
  time-to-first-audio) over a defined post-launch observation window triggers a follow-up decision;
  the escape hatch itself is not built now (Assumption A2).
- **STT failover**: resolved, then withdrawn — automatic in-session failover to a second STT
  vendor was built (FR-012, FR-013, Assumption A3) and removed on 2026-09-30 along with that
  vendor. A persistent STT failure is now an ordinary vendor outage (§6): voice ends, text is
  unaffected.
- **Vendor DPA/retention**: resolved — the running system's config must match the existing PII
  regime (no raw audio by default); the DPA paperwork itself is a compliance action outside the
  spec's surface (FR-019, Assumption A7).
- **Cost model**: resolved — no dollar budget; instead a max-session-duration cap plus per-session
  vendor-usage attributability (FR-014, FR-015, FR-022, Assumption A4). Since 2026-10-02 the cap is
  configurable but off by default (§4.4), so the app's one long-lived session is never cut short.
- **Concurrent-session autoscaling**: resolved — a custom service-emitted active-session-count
  metric drives scaling; the target ratio is tuned during rollout (FR-024, Assumption A6).
- **Voice-specific observability**: resolved — per-segment latency and duration-cap termination
  are recorded/queryable (FR-020, FR-021). STT vendor-per-segment attribution (FR-013) went with the
  failover it tracked (2026-09-30): with one vendor there is nothing to attribute.
- **Proactive voice** (the worker *speaking first*) stays out of scope — the worker pushes a
  notification and the tap opens a normal session (ADR-0006), in whichever modality the user
  chooses.
