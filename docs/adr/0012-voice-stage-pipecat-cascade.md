# ADR-0012 — Voice = a separate Pipecat I/O stage driving the same brain

**Status:** Superseded by [ADR-0014](0014-realtime-fast-agent-front.md) (2026-10-12; originally Accepted 2026-07-16)
**Deciders:** AI concierge track (user decision, 2026-07-16)
**Supersedes:** [ADR-0005](0005-voice-foreground-deferred.md) (the deferral is resolved; its
recorded constraint — reasoning and side-effects must route through our brain + gate — is honored
here by construction)
**Refines:** platform D1.1/D1.13/D1.15 (voice concierge; the foreground technology changes from
"LiveKit + OpenAI Realtime" to a Pipecat cascade; the action protocol and UX rules are retained)
**Relates:** ADR-0001, ADR-0002, ADR-0007, ADR-0008, ADR-0010

## Context

ADR-0005 deferred the voice-foreground pick (LiveKit Agents + OpenAI Realtime speech-to-speech vs a
Pipecat cascade) until the text brain was proven, and recorded one hard constraint: any voice
topology must route reasoning and side-effects through our LangGraph brain and its structural
confirm gate — a foreground that *replaces* the brain is incompatible with ADR-0008.

The user has now resolved the pick: **Pipecat**, with **ElevenLabs** (and whatever further layers a
cascade requires), designed as a **separate input/output stage** targeting the **iOS** client. A
speech-to-speech foreground is off the table for MVP — it is precisely the topology ADR-0005's
constraint warned against, and its "voices the brain's text natively" benefit is replicated well
enough by a low-latency cascaded TTS.

Verified against current Pipecat state: the iOS client SDK exists with both a **SmallWebRTC** and a
**Daily** transport (RTVI protocol); Pipecat ships an **ElevenLabs realtime STT** service
(`scribe_v2_realtime`) and a streaming **ElevenLabs TTS** service; VAD (Silero) and end-of-turn
detection (smart-turn) are first-class pipeline stages.

## Decision

**The voice foreground is a Pipecat cascaded pipeline (STT → brain → TTS), deployed as its own
service — a pure input/output stage that drives the SAME brain through the same conversation
contract as the text client.** Concretely:

1. **A separate deployable.** The pipeline runs in this repo (`src/concierge/transport/`) as a
   third entrypoint/container (`api` / `worker` / `voice`), deployed as a new ECS service
   (`svc_voice`). It contains **no reasoning, no tools, no identity logic** — audio in, transcript
   to the brain, tokens/actions back, audio out.
2. **The brain is consumed over its API, not imported.** The voice stage calls the internal
   `POST /v1/chat` SSE contract (Cloud Map), forwarding the user's credential exactly as the iOS
   text client does. One brain deployment keeps the Principal path, checkpointing, gate, and
   tracing in one place (INV-011), and the voice stage is **not** a second consumer of the tool
   catalog — it does **not** fire ADR-0007's MCP trigger.
3. **The layer stack** (each a swappable Pipecat stage — see `docs/VOICE.md` for the full design):
   - **Transport:** WebRTC via **SmallWebRTC** (self-hosted, no new vendor; iOS pairs with
     `pipecat-client-ios-small-webrtc`). **Daily transport is the drop-in upgrade** if TURN
     coverage / global edge / call observability outgrow self-hosting.
   - **Client protocol:** **RTVI**; the locked action protocol (`show_provider` / `show_slot` /
     `confirm_booking` out; `tapped` / `user_confirmed` in) rides RTVI server/client messages —
     D1.15 unchanged.
   - **STT:** **ElevenLabs Scribe v2 Realtime**; Deepgram Nova-3 is the named fallback stage.
   - **TTS:** **ElevenLabs Flash** (WebSocket streaming, sentence-chunked from the brain's token
     stream).
   - **VAD / turn-taking / barge-in:** Silero VAD + Pipecat smart-turn; interruption cancels TTS
     and the in-flight brain call (safe: writes are gate- and idempotency-protected, ADR-0008).
     > **Superseded by the Amendment below (`voice-concurrency-control`, 2026-08-18):** turn-taking
     > is push-to-talk, not smart-turn inference, and barge-in is dropped.
   - **No wake word** — tap-to-start (D1.10). English-only MVP (FR-006).
     > **Superseded by the Amendment below (`voice-concurrency-control`, 2026-08-18):** tap-to-start
     > is replaced by push-to-talk.
4. **Spoken confirmation is interpreted by the brain, never by the voice stage.** At the confirm
   gate, "yes"/"no" arrives as a transcript; a constrained gate-resume step in the graph classifies
   it. A card tap (`user_confirmed`) remains available concurrently — either modality resumes the
   same paused run.

   > **Note (added at build-out, `voice-pipeline` #14):** this item's wording ("a constrained
   > gate-resume step in the graph classifies it") reads as work the voice build still has to do.
   > It doesn't — `brain/graph.py::classify_confirmation` already satisfies FR-065 for both
   > modalities (it predates this feature's build and is voice-tested at
   > `tests/unit/test_gate.py::test_spoken_yes_commits_identically_to_a_tap`). The decision above is
   > left as originally recorded; no brain change was needed to realize it.
5. **Sequencing is unchanged** (ADR-0002 stands): the decision is made now so iOS and IaC tracks
   can plan; the build remains **P3 (M-AI2)**.

## Alternatives considered

- **LiveKit Agents + OpenAI Realtime (the locked D1.1 path)** — pure speech-to-speech makes the
  multimodal model the brain, discarding the graph, tools, and structural gate (ADR-0005's
  constraint). As a cascade, LiveKit is viable but adds a second agent framework and its
  infrastructure for no capability the Pipecat cascade lacks. Rejected.
- **Import the graph in-process as a Pipecat LLM stage** (the documented Pipecat pattern) — saves
  one in-VPC HTTP hop (~ms) but deploys the brain twice (Bedrock/Redis/Postgres attach on the voice
  service), splits tracing/principal handling, and makes the voice stage a tools consumer.
  Rejected for MVP; recorded escape hatch if the measured TTFT budget fails.
- **WebSocket instead of WebRTC to iOS** — no adaptive jitter/loss handling on cellular; fine for
  server-to-server, wrong for a mobile mic path. Rejected.
- **Pipecat Cloud (Daily's managed hosting)** — conflicts with ADR-0009 (own the runtime on the
  applied ECS estate). Not adopted; re-evaluate only if WebRTC ops burden proves real.

## Consequences

- **+** The brain, tools, gate, and action protocol are untouched — voice is a bolt-on I/O stage,
  exactly what the `transport/` seam was built for. Modality symmetry: text and voice produce the
  same traces, the same confirm flow, the same cards.
- **+** Every vendor layer (STT/TTS/transport) is an independently swappable pipeline stage.
- **+** Voice outage degrades to text: separate service, separate failure domain.
- **−** WebRTC ingress is genuinely new infra: ALB is HTTP-only, so `svc_voice` needs NLB/public-IP
  + STUN, and cellular NATs make a **TURN relay** the main open risk (Daily transport is the paid
  exit). Tracked in `DEPLOYMENT.md`.
- **−** Cascade latency must be actively managed to hold < ~1s first audio: fast tier + prompt
  caching (ADR-0010), sentence-level TTS chunking, verbal acks during long tool runs (the SSE
  tool-activity markers drive them).
- **−** Two new vendor dependencies (ElevenLabs; STUN/TURN) with keys via Secrets Manager; per-turn
  voice cost rides on top of tokens.
- **Cross-track:** the iOS voice spec (WP2.8) was written against the LiveKit client SDK and must
  re-point to the **Pipecat iOS SDK (RTVI + SmallWebRTC transport)**; platform D1.1's foreground
  wording is superseded for this service.

## Amendment (2026-08-18) — push-to-talk supersedes tap-to-start; smart-turn and barge-in dropped

**Status:** Accepted (2026-08-18)
**Amends:** §3 item 3 (turn-taking / barge-in / "no wake word — tap-to-start") of this ADR's
Decision, above. **This amendment records a change of decision going forward; it does not rewrite
or delete the original text**, which remains above, pointer-marked at the superseded lines.
**Decided by:** [`voice-concurrency-control`](../../_spec/features/voice-concurrency-control/specification.md)
Assumption A1, epic [#16](https://github.com/Orkateq/squoot_AI/issues/16), sub-issue
[#17](https://github.com/Orkateq/squoot_AI/issues/17).

**Context.** `voice-pipeline` (epic #1, done) built the cascade this ADR decided, including
tap-to-start turn detection via Pipecat smart-turn and barge-in (interrupting the assistant
mid-utterance, built by sub-issue #7). `voice-concurrency-control` (epic #16) is closing the gap
`voice-pipeline` left open: nothing bounds how many simultaneous calls one instance holds. It found
that end-of-turn *detection* is the more expensive of the two per-session speech models
(`references.md`, "Measured per-session cost") and that inference is a strictly weaker signal than
a control the user already operates directly.

**Decision.** The turn model becomes **push-to-talk**: the user holds a control to speak and
releases it to send, and the release is treated as the authoritative end-of-turn signal — no
inference is consulted. Concretely, superseding this ADR's §3 item 3 and the "no wake word —
tap-to-start" line:

1. **Tap-to-start → push-to-talk.** The control signal marks both start- and end-of-turn. Rationale
   (A1): the control signal is a more reliable end-of-turn marker than inference, and adopting it
   removes the end-of-turn model from every session rather than only tuning it.
2. **Smart-turn is removed from the cascade.** It is no longer constructed per session. Per
   `references.md`'s measured cost table (dev machine, 16 kHz), smart-turn was ~18 MB/session —
   the larger of the two per-session speech models (Silero VAD, ~13 MB, stays; it holds per-stream
   state used for silence-gating while the control is held and is not safe to share). **Assumption,
   not measured fact:** A2 assumes this roughly doubles per-instance session density, because
   dropping the larger of the two costs leaves roughly the smaller one; the dev-machine figures this
   is extrapolated from are explicitly *not* the ARM64 Fargate target. `voice-concurrency-control`
   FR-020's load test on the real target hardware confirms or corrects the density figure — no
   requirement in that spec depends on the number itself.
3. **Barge-in is dropped**, superseding the barge-in behavior this ADR's §3 item 3 specifies
   ("interruption cancels TTS and the in-flight brain call") and that sub-issue #7 built.
   Interrupting the assistant mid-utterance is unsupported under push-to-talk: the user does not
   hold the floor while the assistant speaks, so there is no channel through which an interruption
   signal would arrive. Rationale (A3): acceptable for a booking assistant because the user controls
   when they speak and can end playback explicitly; if barge-in later proves necessary, this
   amendment — not capacity tuning — is the first decision to revisit.

**Consequences.**
- **+** One fewer per-session model and inference pass; the corresponding capacity headroom is the
  reason this amendment exists (`voice-concurrency-control` FR-020/SC-009).
- **+** Removes a failure mode no amount of capacity fixes: being cut off mid-sentence by a wrong
  end-of-turn inference.
- **−** The assistant can no longer be interrupted mid-utterance; a caller who wants to redirect the
  conversation must wait for playback to finish or stop it explicitly, then hold the control again.
- **Unchanged:** everything else in this ADR — the brain-as-API topology, the action protocol over
  RTVI, the confirm gate, STT/TTS vendor picks, transport — is untouched. This amendment is scoped to
  the turn model only.

**Not amended here:** admission/capacity control, the permission artifact, and metrics publication
are `voice-concurrency-control`'s other structural decisions; they extend this ADR's topology rather
than amend it and are not ADR material — see that feature's spec and `docs/adr/0009-aws-runtime-ecs-not-agentcore.md`
for the autoscaling-signal decision they build on.

## Note (2026-09-30) — Deepgram STT fallback removed

The Deepgram Nova-3 fallback stage named in the Decision (§3), and the in-session ElevenLabs →
Deepgram STT failover built for it, are removed from the code. Reason: Deepgram was not used —
OpenAI Realtime ([ADR-0014](0014-realtime-fast-agent-front.md)) is the voice path in use. The
cascade stays as its flag-off fallback (`voice_realtime_enabled=false`) with ElevenLabs as the only
STT vendor and no STT failover; an STT outage now ends voice like any other vendor outage. The rest
of this ADR stands.

## Note (2026-10-12) — ElevenLabs and the cascade removed; superseded by ADR-0014

The cascade this ADR decided — ElevenLabs Scribe v2 Realtime STT → the brain → ElevenLabs Flash TTS,
with the brain-bridge, action-card and holding-ack processors around it — is removed from the code,
along with its selector `voice_realtime_enabled`, the `elevenlabs` Pipecat extra and every
`CONCIERGE_ELEVENLABS_*` setting. Reason: OpenAI Realtime ([ADR-0014](0014-realtime-fast-agent-front.md))
has been the only voice path in use since 2026-09-30 and was proven on real calls, so the flag-off
fallback was dead weight that every change still had to keep working. Realtime is now the only
pipeline; there is no second voice vendor, and a realtime outage degrades to text.

What this ADR established and the realtime path still runs on is kept: Pipecat as a separate I/O
stage over SmallWebRTC, the brain reached only over `/v1/chat`, push-to-talk (the amendment above),
the RTVI credential refresh, and the gate resolving on the caller's verbatim words. The stage-order,
STT and TTS sections above are history.

## References

- `docs/VOICE.md` (the full voice-stage design), `docs/ARCHITECTURE.md §7`, `docs/DEPLOYMENT.md`
- `src/concierge/transport/` (the seam this fills at P3)
- Pipecat docs: iOS SDK overview & SmallWebRTC client transport; ElevenLabs realtime STT
  (`scribe_v2_realtime`) and TTS services; smart-turn; RTVI protocol
- ADR-0005 (superseded), ADR-0008 (gate/write safety), ADR-0010 (fast tier, TTFT budget)
- `_spec/features/voice-concurrency-control/` (this amendment's spec), epic #16, sub-issue #17
