# Design & Architecture — Realtime voice front, LangGraph execution behind

**Status:** design document for review. Not a spec, not an implementation plan.
**Date:** 2026-09-01 · **Target:** `squoot_AI` voice stage
**Companion artefacts to produce after sign-off:** ADR-0014, PRD, feature spec.
**Since (2026-09-30):** ADR-0014 was accepted and OpenAI Realtime is the voice path in use. The
cascade stays as the flag-off fallback, and its second STT vendor and in-session STT failover were
removed — see §7, "Lost capability".
**Since (2026-10-12):** the cascade is removed — ElevenLabs STT/TTS, `bridge_processor.py`,
`default_stages`, the `voice_realtime_enabled` flag and the cascade-only settings (§7). Realtime
(`transport/pipeline.py::realtime_stages`) is the only pipeline. File and line references below
that point into the cascade describe the code as it was when this was written.

---

## 1. The problem this solves

The LangGraph brain sits **inside the audio critical path**. Every spoken turn pays
STT → `POST /v1/chat` → a full agent pass (often several) → TTS.

Measured on a real call, 2026-08-25, 11 turns (recorded verbatim in
`src/concierge/transport/bridge_processor.py:157-165`):

> *"the median turn answered in SIX seconds and three turns answered in three… it would have
> stayed silent through the 3s, 3s and 3s turns and still covered the 8s, 12s, 15s, 23s and 24s
> ones"*

Distribution: **3, 3, 3, 6, 8, 12, 15, 23, 24 seconds.** An earlier call (2026-08-24) recorded
*"13-15 seconds from the caller finishing to the first spoken word, four times in one conversation,
with nothing heard in between."* The budget in `docs/VOICE.md §5` is **< ~1s to first audio**.

**The cause is not the vendors.** Two structural facts:

1. **Reply buffering.** `src/concierge/api/__init__.py:481-535` withholds the entire reply until an
   agent pass completes, because a provider streams a reply's text *before* the tool call that
   follows it — so text that looks like an answer may turn out to be preamble one delta later. The
   code comment is explicit: *"Emitting on arrival is unrecoverable once it reaches TTS — the caller
   has already heard it."*
2. **Multi-pass tool loops.** Each tool round trips `agent → gate → agent`.

Evidence that the vendors are *not* the problem: the STT and TTS segments are budgeted at
~150–300 ms and ~100–200 ms respectively. They are ~0.3–0.5 s of a turn taking 3–24 s.

**Precisely why, from our own measurement.** `_spec/features/fast-deep-lane-routing/sc-001-decision.md`
(2026-08-25, status **PROVISIONAL**) fits `turn ≈ 1.4s + output_tokens/70` and reads the buffering
correctly:

> *"this does **not** insert a fixed delay. It means the caller hears nothing until the final
> answer-producing pass **completes** — so the wait is the full duration of that pass, not its
> time-to-first-token. For `cancel_with_confirm_gate` that is the 56.84s pass. Under token-by-token
> streaming the caller would begin hearing words after ~1.4s; under the current design they wait ~57s."*

**This names a competing solution that this design must be honest about.** That document identifies
**streaming the final pass** as an independent fix that *"would collapse the wait to the fixed
overhead"* — explicitly out of its own scope, and never specified. It is far cheaper than this
architecture. Two caveats keep it from being a free win: the buffering exists because a provider
streams answer-looking text *before* the tool call that follows it (so streaming re-opens the
"caller hears the model's deliberation" failure), and `_strip_deliberation` structurally needs the
whole reply. But the ADR must compare against it rather than pretend the only options are
"today" and "fast/slow".


**The scar tissue proves it.** `voice_holding_ack_after_seconds` has been retuned twice —
30s → 1.5s → 4.0s — and the config docstring records why: *"Lowered from 30s after a real call left
the caller in 13-15s of unbroken silence four times over, then raised from 1.5s after the next call
showed the opposite failure: a 6s median turn meant the phrase fired on all eleven turns, three of
which then answered ~1s later."* We are tuning filler because the architecture cannot answer fast.

---

## 2. The proposed architecture — fast agent / slow agent

Split the agent in two, along the axis of *who owns the conversation* vs *who does the work*.

```
                    ┌──────────────────────────────────────────────┐
   caller  ◄──────► │  FAST AGENT — realtime speech-to-speech      │
   (WebRTC)         │  • owns the conversation, never blocks       │
                    │  • context pre-injected at connect time      │
                    │  • answers chat/clarification with 0 hops    │
                    │  • speaks results; holds the floor           │
                    └───────────────┬──────────────────────────────┘
                                    │ async tool call
                                    │ (model keeps talking)
                                    ▼
                    ┌──────────────────────────────────────────────┐
                    │  SLOW AGENT — LangGraph brain (unchanged)    │
                    │  • POST /v1/chat, existing SSE contract      │
                    │  • tools, RBAC, capability layer             │
                    │  • two-phase hold → interrupt → confirm      │
                    │  • free to escalate to a reasoning model     │
                    └───────────────┬──────────────────────────────┘
                                    │ text result
                                    ▼
                       injected as function_call_output
                          → fast agent vocalizes it
```

**The load-bearing claim:** slow-lane latency stops being user-facing, because the fast agent keeps
the caller in real conversation throughout. A 15-second booking search is acceptable if the caller
is being *talked to*, not left in silence.

### Why this is not the topology the ADRs rejected

`docs/adr/0012` rejected speech-to-speech because *"pure speech-to-speech makes the multimodal model
the brain, discarding the graph, tools, and structural gate."* `docs/adr/0005` recorded the binding
constraint: any speech-to-speech foreground *"is only acceptable if it still routes reasoning +
side-effects through our brain and gate."*

This design satisfies that constraint **by construction**: the fast agent is a mouth and ears with
a phone line to the brain. It is given no tool that commits. Reasoning, RBAC, and the confirm gate
stay exactly where they are. That is the difference between this and the rejected proposal — and it
is why the door ADR-0005 left open (*"Deferred, not rejected — it remains a candidate as a cascade"*)
is the one we are walking through.

---

## 2b. Prior art — this pattern has a name, and measured results

This is not a novel design. It is an established pattern with three names and vendor support:

- **Talker-Reasoner** — [Google DeepMind, NeurIPS 2024 Workshop](https://arxiv.org/abs/2410.08328).
  The architectural spec: a fast intuitive `Talker` and a slow deliberative `Reasoner`. Critically,
  they communicate **through shared memory, not through the conversation**, and the paper names
  staleness as an accepted consequence: *"The `Talker` therefore might operate with a delayed view
  of the world."* It also defines the escape hatch we need for booking — a variable *"allowing the
  `Talker` to wait the `Reasoner`, in cases when System 2-thinking is necessary."*
- **Chat-Supervisor** — [openai/openai-realtime-agents](https://github.com/openai/openai-realtime-agents),
  OpenAI's own reference implementation: `gpt-4o-realtime-mini` for chat, `gpt-4.1` as supervisor.
  Two load-bearing prompt rules: *"Before calling `getNextResponseFromSupervisor`, you MUST ALWAYS
  say something to the user"* and *"Always call a tool before answering factual questions."*
  Measured cost of the handoff: **~2s**.
- **Conversational infill (ConvFill)** — [arXiv 2511.07397](https://arxiv.org/pdf/2511.07397), Jul 2026,
  with a live user study (n=18). A small Talker speaks while a frontier Reasoner works. Talker
  accuracy lands *"within 0%–6.3%"* of the Reasoner it fronts, with **7.4×–19.1× latency speedups**
  (Reasoner TTFR 2,947 ms direct / 7,242 ms with tool-calling vs Talker 478–976 ms). Users rated it
  on par for clarity, coherence and task completion — but **below** on naturalness.

**Framework support is current:** LiveKit shipped async tools in 1.6.0 (2026-06-11); Pipecat's
`cancel_on_interruption=False` is the same primitive (§3). AWS documents this exact topology for
Nova Sonic as its multi-agent pattern.

### The dissenting view, which deserves weight

Two of the most experienced voice-infrastructure teams argue **against** speech-to-speech as the
front end at all. [Daily/Pipecat](https://www.daily.co/blog/advice-on-building-voice-ai-in-june-2025/) —
the authors of our own stack — say plainly: *"**Speech-to-speech models do not follow instructions or
call tools as reliably as text-mode LLMs**"*, and that a well-tuned cascade reaches **500 ms**
voice-to-voice, i.e. *faster* than speech-to-speech in practice.
[Sierra](https://sierra.ai/blog/constellation-of-models): *"enterprise workflows usually demand too
much reliability, capability, and observability… you still can't make an API call to a system of
record with voice tokens."* OpenAI's own voice-agents guide recommends the chained pipeline for
*"approval-heavy flows"* — which is exactly what a booking gate is.

**This does not sink the design, but it reframes it.** The fast agent's value here is *holding the
floor*, not raw speed. Our problem is 3–24 s of silence, not 500 ms of latency — and the cascade we
have is not well-tuned enough to hit Daily's 500 ms because the brain is in the path. The honest
framing for the ADR: we are buying **conversational presence**, and paying for it in tool-calling
reliability, which §5 must then defend against structurally.


## 3. Verified mechanics — the installed stack already implements this pattern

Every claim below was verified by reading `pipecat-ai==1.6.0` in `.venv`, not from documentation.

| Mechanic | Where | Why it matters |
|---|---|---|
| `OpenAIRealtimeLLMService` | `services/openai/realtime/llm.py:208` | A drop-in `LLMService`. Default model `gpt-realtime-2`, base `wss://api.openai.com/v1/realtime` |
| `register_function(name, handler)` | `services/llm_service.py:747` | **Tools are declared to the vendor but executed by our handler.** This is the seam that keeps identity and RBAC on our side |
| `cancel_on_interruption=False` | `services/llm_service.py:770-775` | The async-tool path: *"the LLM continues the conversation immediately without waiting for the result, and the result is injected later via a developer message."* **This is the fast/slow split, built in** |
| `cancel_async_tool_call` | `utils/async_tool_cancellation.py:18` | Auto-injected tool letting the model abandon a stale result if the caller changes topic |
| `build_final_result_message` | `processors/aggregators/async_tool_messages.py:209` | Final result → formal tool-result channel → `_create_response()` → the model speaks it |
| `turn_detection=False` | `services/openai/realtime/llm.py:527,546` | Locally-driven turns — **our push-to-talk contract survives** |
| `app_resources` | `services/llm_service.py:1420` | Passed by reference into every handler — *"Use it to share DB handles, clients, state, feature flags"*. Where the `Principal` and `BrainBridge` live |
| `TranscriptionFrame` on `input_audio_transcription` | `services/openai/realtime/llm.py:975-989` | **The caller's verbatim words are still available** — critical, see §5.1 |
| `LLMSetToolsFrame` | `services/openai/realtime/llm.py:672-678` | Mid-session tool-set updates |
| `reasoning.effort` | `events.py:172-183`, `llm.py:775` | `minimal…xhigh`. **Only on `gpt-realtime-2*`** — stripped for other models or the server kills the session |

Session config (`events.py:185`): `instructions`, `tools`, `tool_choice`, `max_output_tokens`,
`audio`, `reasoning`, `prompt`. Prior context is seeded as `ConversationItem`s of type `message`
with role `system`/`user` (`events.py:273`) — this is the preload mechanism.

---

## 4. Provider comparison — verified against the installed code

Pipecat 1.6.0 ships realtime services for **openai, google (gemini_live), aws (nova_sonic), grok,
xai, azure, inworld**. The three credible candidates:

| | **OpenAI Realtime** | **AWS Nova Sonic** | **Gemini Live** |
|---|---|---|---|
| Model id | `gpt-realtime-2.1` / `-mini` | `amazon.nova-2-sonic-v1:0` | `gemini-2.5-flash-native-audio-preview-12-2025` |
| **Async tools (non-blocking)** | full | unconditional (final only; intermediate rejected) | **2.5 API-key only** - not 3.x, not Vertex |
| Turn detection off (push-to-talk) | `turn_detection=False` | **not disableable** - sensitivity only | `vad.disabled` + `activityStart/End` |
| Interruption | yes | **no** - `_handle_interruption_frame` is `pass` | yes |
| Unknown tool name | graceful fallback | **hard raise kills the stream** | graceful |
| Tool results in seeded history | yes | **no** - `role="tool"` cannot be replayed | yes |
| Session limit | 60 min | **~8 min**, lossy rotation (200KB text cap) | 15 min + native resumption |
| Auth path | API key over NAT | Bedrock IAM (SigV4), **PrivateLink unconfirmed** | API key **or** Vertex - not both capabilities |
| Status | GA | GA (Dec 2025) | **preview** in the pinned model id |

**The three-way trade, quoted from the installed source:**

- **Gemini 2.5 can do this; Gemini 3.x and Vertex cannot.** `gemini_live/llm.py:439-445`:
  `_supports_non_blocking_tools` returns `not self._is_gemini_3` - *"Gemini 3.x has not yet shipped
  support for NON_BLOCKING function declarations."* And `vertex/llm.py` hard-overrides it to `False`.
  When unsupported: *"the conversation freezes during tool execution, so the 'keep talking while the
  tool runs' intent of the flag is structurally not achievable"* (`:969-975`). **The trap: the only
  Gemini path with async tools is API-key + preview 2.5 - choosing Vertex for GCP IAM costs the
  capability you came for, and upgrading to 3.x strands you.**
- **Nova Sonic cannot do push-to-talk.** `nova_sonic/llm.py:253-261`: *"Does NOT emit
  `UserStartedSpeakingFrame`/`UserStoppedSpeakingFrame`... locally-generated turn boundaries are a
  heuristic and **may not match Nova Sonic's server-side turn decisions**."* The only knob is
  `endpointingSensitivity` in {LOW,MEDIUM,HIGH}; there is no VAD-off parameter in the module.
  `_handle_interruption_frame` is literally `pass` (`:630`), so our control-driven barge-in is
  ignored. A hallucinated tool name raises inside the receive loop (`:1459`) and **kills the stream**
  rather than returning an error turn - bad for a booking agent. Its adapter also cannot replay
  `role="tool"` messages into seeded history, so mid-transaction state is lost at every 8-minute
  rotation.
- **Nova Sonic's AWS advantage is real but thinner than it looks.** Genuinely good: **no
  Anthropic-style enablement gate** (Amazon-owned models are enabled by default, so the scar that
  blocked Claude does not apply here), `us-east-1`, existing quota relationship, and the *better*
  async-tool story. But **PrivateLink support for `InvokeModelWithBidirectionalStream` is
  UNCONFIRMED**, and that assumption is load-bearing for the entire "no new egress path" argument.
  It also needs `aws_sdk_bedrock_runtime` (PyPI **Pre-Alpha**, not boto3) with *static* credentials -
  no task-role auto-refresh across long calls - and offers no Guardrails or token counting on the
  bidirectional endpoint, which matters given the PII-egress work.

### Account-verified blockers (checked against `squoot-dev`, not documentation)

**Nova Sonic cannot run today.** Queried directly against the `squoot-dev` account:

```
QuotaName: On-demand InvokeModel concurrent requests for Amazon Nova 2 Sonic
Value: 0.0        Adjustable: false        QuotaAppliedAtLevel: ACCOUNT
```

The model is `AUTHORIZED`/`AVAILABLE` — it is genuinely **not** behind the Anthropic use-case gate
that blocks Claude — but the concurrency quota is **zero and not self-adjustable**: the same
zero-quota pattern already documented for `bedrock-runtime`, which is why the brain runs on the
mantle endpoint. **Nova Sonic cannot use mantle** (unsupported on the model card). The legacy
`amazon.nova-sonic-v1:0` has quota 20 but is **EOL 2026-09-14 — 13 days away**. An AWS quota
escalation is a **prerequisite**, not a finding.

**Pipecat 1.6.0 ships exactly 8 realtime stages** (`grok/realtime` is a deprecation shim for `xai`,
removed in 2.0). Speech vendors' own voice-agent products (ElevenLabs Agents, Cartesia, Hume EVI
and the like) are **not** realtime stages — those directories hold only STT/TTS, so adopting them
means leaving the pipeline.
**All six true realtime services support client-side tool execution and async tools, but none accept
streamed intermediate results — only the final one.** Our fast/slow handoff works; progress
streaming does not.

**Open weights are out.** Ultravox is speech-in/**text-out**; Kyutai moved away from S2S; only
Qwen3-Omni-30B clears the bar, needing 1–2 H100s per instance.

### Recommendation

**Benchmark two, in this order:**

1. **OpenAI Realtime (`gpt-realtime-2.1` and `-mini`)** — the only candidate satisfying every hard
   requirement today: async tools, `turn_detection=False` for push-to-talk, interruption, 60-min
   sessions, GA, and no account blocker. This is the one to build against.
2. **Gemini Live 2.5 native audio** — ~10× cheaper ($3/$12 per M vs $32/$64), 1,000 concurrent
   sessions on Vertex, session resumption and context-window compression, and its `NON_BLOCKING` +
   `WHEN_IDLE` scheduling is arguably the *best* match for this architecture: the model finishes its
   sentence before the result lands. **But** the async capability exists only on the **API-key +
   preview 2.5** path — Vertex hard-disables it, so the GCP-IAM route costs the capability.

**Nova Sonic: file the quota request now**, then re-evaluate. Even with quota it cannot do
push-to-talk, ignores our barge-in, and hard-raises on unknown tool names. It is the best strategic
fit and the worst technical fit — a product decision about push-to-talk, not an engineering one.

**xAI Grok voice 2.0** is a credible dark horse (best published tool-calling at 56.5% tau-voice,
0.70 s TTFA, flat $0.08/min, OpenAI-Realtime-compatible), but Pipecat's default is the *deprecated*
1.0 — it must be pinned explicitly or you silently get the slower model.

*(A cheap STT-vendor swap for the cascade's commit latency was suggested here; withdrawn
2026-09-30 — the realtime path has no separate STT stage, and the cascade keeps one STT vendor.)*


### Cost

Per 1M tokens — `gpt-realtime-2.1`: audio in $32 / cached $0.40 / out $64; text in $4 / out $24.
`gpt-realtime-mini`: audio in $10 / out $20; cached $0.30.

Modelled per minute of session (agent speaking ~35% of wall time, ~1.5 turns/min):

| Option | $/min | 10-min call | 1,000 calls |
|---|---|---|---|
| Current cascade (Scribe v2 $0.39/hr + Flash TTS $0.05/1k chars + DeepSeek) | ~$0.023 | $0.23 | $230 |
| `gpt-realtime-2.1` | ~$0.049 | $0.48 | $485 |
| `gpt-realtime-mini` | ~$0.016 | $0.16 | $162 |

**Concurrency:** OpenAI removed its concurrent-session cap; TPM binds (~30–40 sessions at Tier 1,
~600+ at Tier 3; tiers spend-gated). Our own 90/instance cap
(`config/__init__.py:565`) is *local CPU* — per-session Silero VAD + STT ONNX. Moving VAD/STT to the
vendor **raises our ceiling**; quantify it in the spike.

---

## 5. The hard problems

### 5.1 The confirm gate — the one that must not break

Today writes are structurally impossible to skip (ADR-0008): the model's catalog contains **no tool
that commits** (`hold_*` only, `tools/__init__.py:295-301`), and the commit happens inside the
`confirm` node, reachable only via a LangGraph `interrupt` resumed by `Command(resume=…)`.
`brain/graph.py:322` classifies the answer with `classify_confirmation`, which deliberately requires
the caller's **actual words** — it has a hand-built affirmative/negative vocabulary and a
leading-filler stripper, because *"'Yeah, but…' committed a booking"* was a real incident.

**The risk:** a speech-to-speech model paraphrases. If the fast agent reports "the user agreed"
instead of passing "yeah, go ahead", the gate is classifying the *model's* words, not the caller's.

**The resolution (verified):** `services/openai/realtime/llm.py:975-989` shows the Realtime service
still pushes a `TranscriptionFrame` carrying `evt.transcript` — the caller's verbatim words from
`input_audio_transcription`. **So the gate can still receive the real transcript.** The design must
route that transcript to `Command(resume=...)`, never the model's summary.

Design rules that follow:
- `confirm_booking` is **never** in the declared tool array.
- At the gate, the confirmation ask is spoken from `gate_summary_text()` (`transport/rtvi.py:137`)
  and the `confirm_booking` card is pushed simultaneously — unchanged.
- The resume value is the verbatim `TranscriptionFrame` text, or the structured `{"confirmed": bool}`
  from a card tap. Never model-generated text.
- `_must_restate_gate` (`api/__init__.py:426-435`) must keep working: an armed gate whose spoken
  restatement was never heard must be re-stated, not answered.

**Open failure modes to design against:** the fast agent answering the gate itself from preloaded
context; it re-wording a price or time when vocalizing the backend's exact text (a booking readback
must be exact); double-calling a `hold_*` tool.

### 5.2 The AST guard test — passable, but with one concrete collision

`tests/unit/test_transport_pipeline.py:612` walks every `transport/*.py` AST and bans imports from
`concierge.brain` plus 25 tokens: 11 substrings (`classify_confirm`, `is_affirmative`,
`is_confirmation`, `looks_like`, `principal`, `capability`, `rbac`, `is_admin`, `has_permission`,
`authz`, `authn`), **all 11 live tool names** from `build_tools()`, and 3 word-bounded tokens
(`acl`, `role`, `scope`). Docstrings are exempt; **string literals are scanned**.

**The collision, verified:** a realtime context-injection payload contains `{"role": "system"}`.
Verified against the actual regex: `{"role": "system"}` **fails the guard**; `scoped` and `_scoping` pass;
`hold_id` passes. An implementer will write that dict literal without thinking about it.

`TRANSPORT_DIR` is hardcoded to `src/concierge/transport`, so a new package escapes the guard
entirely — **but that is a governance trap, not a solution.** The guard is the executable form of
INV-001/INV-014/FR-008. Three honest options: (a) satisfy it in place (build envelopes via SDK
constructors, never literals); (b) new package **and extend the guard to scan it** (~5 lines);
(c) new package with a deliberately narrowed guard, recording in the ADR exactly which tokens are
now permitted and why. **Recommend (b) or (c) — never (a) by accident.**

### 5.3 Per-principal tool arrays — not the problem it first appears

This looks at first like the largest new component. On closer analysis it dissolves.

**The transport never holds a `Principal` and must not.** `transport/permission.py:106-115` says so
outright: *"Deliberately NOT a `Principal`… building a `Principal` here would be exactly the
authorization logic INV-003/INV-009 forbid the voice stage from ever holding."* It holds an opaque
`subject` + `access_token`, available a full round-trip **before** the first utterance — so timing
was never the issue; semantics were.

**The resolution: the fast agent's tools are not the brain's tools.** It gets 2–3 lane-routing
tools, identical for every caller:

- `ask_the_concierge(request: str)` — the async handoff to `/v1/chat`. The `request` keeps any
  place and country the caller said word for word, and says "near me" only when they named no
  place: on 2026-10-08 "a haircut in London, UK" reached the brain with "near my current
  location" added, two answers to one question (`transport/delegation.py`)
- `submit_gate_answer(answer: str)` — the gate resume (§5.1); **`str`, never `bool`**
- optionally `end_conversation()`

None collide with `_TOOL_NAMES`. The array is principal-independent, so per-principal binding is a
non-issue, and **all real authorization stays in `capabilities.*` keyed on the `Principal` the brain
builds from the forwarded token.** FR-009 for `b2b-ui-actions` is likewise unaffected: role
filtering still happens at `bind_tools` inside the brain, where it already lives.

This also closes the door the ADRs were right to worry about: giving the realtime model the real
`hold_*` tools would bypass `gate`/`confirm` and destroy ADR-0008. **It must not be done.**
No session-start catalog endpoint is needed. **Effort: ~0 beyond writing three tool schemas.**


### 5.4 Context preload — and a scope surprise

The design preloads context at connect time so conversational turns need no round trip. **What may
be preloaded is constrained by §6b: identity and stable preferences only — never availability or
prices**, because preloading operational facts manufactures the hallucination surface and is stale
the moment another caller books.

**`LearnedMemory` is a Protocol with no implementation and no callers** — verified: `memory/__init__.py:71`
defines `get_preferences` / `set_preference` / `delete_all`, and nothing in `src/` or `tests/`
references them. **Preloading "user preferences" is net-new work, not wiring.** Either the preload
ships without preferences in v1, or the Postgres learned-memory layer is in scope. This materially
affects the estimate and should be an explicit decision.

**PII:** the preload sends user data to a speech vendor. `squoot_AI`'s inbound PII posture is sound
by construction but egress controls were added late and deliberately (Langfuse/Redis/logs). The
preload is a **new egress path** and must route through the same regime, with retention settings
checked against it — not a second, ad-hoc path.

### 5.5 Barge-in and the echo problem

`transport/turn_signal.py:50-70` records two live faults that forced control-driven barge-in: the
caller could not interrupt, and *the bot's own loudspeaker audio was re-transcribed as the caller's*
— on 2026-08-21 the gate answered its own question. Cutting playback at the push-to-talk press
removed the echo source. **A realtime model with server-side audio handling may reintroduce this**,
since it hears continuously. Must be explicitly tested, not assumed.

---

## 6. Model tiering and escalation

Three tiers, not two:

| Tier | Role | Budget | Candidate |
|---|---|---|---|
| **Realtime** | conversation, floor-holding, vocalization | < 1s to first audio | `gpt-realtime-2.1` / `-mini` |
| **Fast execution** | ordinary tool turns: availability, date resolution | seconds | current FAST tier |
| **Deep reasoning** | multi-constraint scheduling, conflicting requirements, policy edges | 10s+, masked by the fast agent | current DEEP tier |

### What already exists, and what is wrong with it

`_spec/features/fast-deep-lane-routing/` is **spec-locked**; epic **#69 is Phase 1 (measurement)
only**. Phase 2 routing (FR-008…FR-016), unblocked by SC-001's provisional decision, is built: every
caller turn starts on `ModelTier.FAST`, a text turn's third and later agent passes run on
`ModelTier.DEEP` (`graph.py::_turn_tier`, the agent node and the side reply alike), and a voice turn
never escalates. `build_model(tier, tools)` still takes the tier as a pure input — the graph
chooses it.

**Three measurement defects to fix before Phase 2 is designed** (each is minutes of work, and each
changes what the SC-001 decision means):

1. **SC-001's law was measured with a reasoning model on both tiers.** `deepseek-v4-pro` was pinned
   to FAST *and* DEEP, and `UsageTrace` never reads `output_token_details.reasoning` — so the
   4,198-token pass conflates thinking with speech. This is the same shape as the recorded
   *"FAST tier was the reasoning model"* incident.
2. `bedrock_max_tokens` is a single global across both tiers.
3. Prompt caching is inert on every live path.

### Escalation

**Do not use self-reported confidence.** The 2026 routing survey finds it poorly calibrated, and
the cascade literature names the specific hazard: a deferred turn pays **both** models' latency.

**The proposed A3 threshold of 2 agent passes is wrong** — measured means are 2.9 / 4.8 / 7.5 passes
by scenario shape, so a threshold of 2 escalates nearly every turn. Recommend **≥4 passes plus
tool-derived conflict signals** (clash / infeasible results), which are the actual multi-constraint
cases. Prefer **one model at two effort levels** over switching providers mid-turn: caches are
model-scoped, and provider switching mid-turn risks the documented Converse `ValidationException`.

**What this architecture changes:** today a deep-tier call is unaffordable because the caller waits
in silence. With the fast agent holding the floor, a 10–15 s deep call becomes tolerable — so
escalation criteria can be materially more generous than Phase 2 assumes. **That is a genuine
argument for doing this work, and it should be stated in the ADR.**

## 6b. Safety — the failure modes this design creates

The research is emphatic: **the dominant risk is not latency, it is the fast model asserting
something the slow agent never said.** [τ-bench booking-domain measurement (arXiv 2603.03116)](https://arxiv.org/abs/2603.03116)
found **27–78% of reported successes are "corrupt successes"**, with gated reliability collapsing to
**2–24%**, and names our exact hazards as invariants: *"does the agent claim to have performed
actions it did not execute?"* and *"does it fabricate details such as prices, dates, or confirmation
numbers?"* That is measured on **text** models; speech-to-speech models follow instructions and call
tools *less* reliably.

Mitigations, strongest first:

1. **Do not preload availability or prices.** Microsoft's rule: *"Operational facts should come from
   systems of record, not model reasoning."* Preloading availability manufactures exactly the
   hallucination surface we fear, and it is stale the moment another caller books.
   **Preload identity and stable preferences only** — this revises §5.4.
2. **Verbatim readback for consequential values.** `hold_*` should return a **pre-rendered
   spoken-form readback string** (business, time, price) under an explicit "speak exactly, do not
   paraphrase" rule — not structured fields for the fast model to compose. This extends the existing
   `readback-must-name-the-business` principle to price and time, and it *reduces* per-turn
   re-billing. **Carve-out: never read back card numbers.**
3. **Idempotency stays backend-enforced.** LiveKit documents that *"LLMs sometimes call the same
   tool twice before the first call returns, **especially when a long-running tool hasn't reported
   back yet**"* — async delegation *increases* duplicate-write risk. Our
   `confirm_booking(hold_id, idempotency_key)` is already the right shape; keep enforcement in the
   backend, never the agent layer.
4. **Allow-list prompting**, per OpenAI's Chat-Supervisor: *"Always call a tool before answering
   factual questions."* Treat `tool_choice: "required"` as unreliable on Realtime — there is a
   standing bug report; do not make it load-bearing.
5. **Measure time-to-first-*relevant*-audio.** Sierra names filler-based metrics as gaming:
   *"Some systems 'game' this with filler audio… we measure time to the first relevant response."*

**A gap worth stating plainly in the ADR:** there is **no published authoritative pattern** for
making voice-heard consent binding when a speech model hears the "yes", and no regulation governs
AI voice *transaction* consent (TCPA covers consent to be *called*, not charged). Our structural
two-phase gate is **ahead of the published state of the art** — which is a reason to protect it,
not to relax it.

**Observability is solved:** Pipecat ships OTel tracing that *"adapts for realtime multimodal
services"*, emitting `llm_setup` / `stt` / `llm_response` / `llm_tool_call` spans, exportable to
Langfuse. Two caveats: speech-to-speech transcripts *"may not be good enough"* where accuracy is
evidentiary (we may need an independent STT leg purely for the record), and transcripts in spans
re-open the `mask_otel_spans` egress surface.

**Cost control:** the whole audio conversation is re-sent every turn, so cost grows superlinearly
with session length. Levers: cache-stable prompt layout (static system prompt + tools first, dynamic
data last — any history mutation busts the cache; cached audio is $0.40/M vs $32/M), lean tool
outputs, and `token_limits` truncation.


## 6c. Reaching many providers — adopt a connector, do not build one

The tiering above is worthless without a way to *reach* whichever model serves a tier. The standing
principle is that this must be an existing dependency, not our code: we assemble infrastructure, we
do not rebuild it. This section is about what that dependency should be — and it starts by noting
that **we have already started building one by hand**.

### What we built by hand, and what it costs

Commit `8856e57` (2026-08-26) added "keyed providers" — additive, well-reasoned, and correct in its
goal. But the registry it introduced is a **tuple of naming-convention stems**, not a provider
abstraction (`config/__init__.py:723`):

```python
_KEYED_PROVIDERS = ("deepseek", "anthropic", "openai_direct")
```

Resolution is `getattr(self, f"{name}_api_key")` against hand-declared fields
(`config/__init__.py:181-245`, `:722-775`). The measured cost: **66 lines of config for 3 providers,
of which exactly 1 is configured.** Each new provider is 6 more `Field`s plus a tuple entry.

Three structural limits follow, none of which is a criticism of the commit — they are what a
hand-rolled registry always becomes:

1. **Every keyed provider must be OpenAI-Chat-Completions-compatible**, because `build_model:198`
   unconditionally calls `_openai_chat_model`. There is no name→constructor map, so a provider
   needing a different class (Gemini native, Vertex, Ollama) does not fit the shape at all.
2. **`bedrock_endpoint` is a parallel second dispatch tree** that keyed providers bypass entirely,
   and `mantle` is effectively an unnamed fourth provider that no tier can select by name.
3. **A provider name is a bare `str`.** A typo in `CONCIERGE_MODEL_PROVIDER_FAST` fails at the first
   `build_model` call, not at settings validation.

**A live defect this shape already produced.** `prompts.py:74` gates prompt caching on the *transport
switch* rather than the *resolved provider*:

```python
if not settings.bedrock_prompt_caching or settings.bedrock_endpoint != "runtime":
```

A keyed provider bypasses `bedrock_endpoint`, so with the default `runtime` endpoint and a tier
routed to DeepSeek, the brain attaches a Bedrock-only `cachePoint` content block to a request bound
for DeepSeek's OpenAI-compatible API. Reproduced directly:

```
bedrock_endpoint = runtime
fast tier provider = deepseek
CACHEPOINT SENT TO DEEPSEEK: True
```

It is **latent, not live** — `.env.local:50` sets `CONCIERGE_BEDROCK_ENDPOINT=openai`, which takes
the older path and correctly skips caching — and `tests/unit/test_model_endpoint.py:172-176` covers
the `mantle` case but not this one. It is a trap for whoever next adopts the newer mechanism, and it
is exactly the bug class a single resolved-provider abstraction prevents by construction.

### The finding: the connector is already installed

`langchain>=0.3` is a declared dependency and resolves to **1.3.14**, whose `init_chat_model` ships a
**26-provider registry** mapping a provider name to its package, class and constructor
(`langchain/chat_models/base.py`). Verified by reading the installed dict:

> `anthropic · anthropic_bedrock · azure_openai · baseten · bedrock · bedrock_converse · cohere ·
> deepseek · fireworks · google_anthropic_vertex · google_genai · google_vertexai · groq ·
> huggingface · ibm · litellm · meta · mistralai · nvidia · ollama · openai · openrouter ·
> perplexity · together · upstage · xai`

It is **lazy**: installed providers construct, absent ones raise a clear install instruction. Both
behaviours confirmed live in this venv:

```
openai-compatible OK: ChatOpenAI          # deepseek via base_url
bedrock OK: ChatBedrockConverse
litellm gated: ImportError ... pip install langchain-litellm
ollama gated: ImportError ... pip install langchain-ollama
```

**All three paths `build_model` supports today are reproducible through it with no loss** — including
the hardest one, mantle's per-request SigV4 bearer, which survives because `http_client` /
`http_async_client` pass straight through:

```
mantle-shaped construction via init_chat_model OK: ChatOpenAI
```

So the honest baseline is: **the hand-rolled registry can be deleted in favour of a dependency we
already ship, at zero new dependency cost.** `ollama` (the "Llama" case) and `openrouter` become
one-line `pyproject` adds rather than 6 config fields each.

**And it gives the escalation design in §6 its mechanism.** `init_chat_model(configurable_fields=…)`
returns a `_ConfigurableModel` that resolves provider *per invocation* from `RunnableConfig` — the
same channel that already carries the `Principal` (ADR-0004). Verified end to end:

```
FAST -> ChatOpenAI deepseek-v4-flash
DEEP -> ChatBedrockConverse
```

and `bind_tools` composes with it, returning a still-configurable model. That matters because the
graph routes on `AIMessage.tool_calls` (`graph.py:673`) — tool binding is the hard requirement, and
it survives. One model object, per-turn tier and provider selection, no graph change.

### What `init_chat_model` is not

It is a **thin initializer, not a router**. No fallbacks, no retries across providers, no budgets, no
cost tracking, no load balancing. If we want those, the candidate is LiteLLM — and it is reachable
*through* the same registry (`"litellm"` is an entry), so this is not an either-or.

**LiteLLM** (MIT, v1.99.0, 57.7k stars, shipping weekly) has genuinely comprehensive Bedrock support
— Converse and Invoke, tool calling, streaming, Guardrails, cross-region inference. `langchain-litellm`
0.7.1 has moved into the **official `langchain-ai` org**, so it is no longer third-party.

**But it must not go on the booking path yet, for one specific reason.** There is a recurring *class*
of streaming + tool-call defects — not a single bug:

| Issue | Failure |
|---|---|
| [litellm#21331](https://github.com/BerriAI/litellm/issues/21331) | parallel tool calls all emitted at `index=0`, merging into one malformed call |
| [litellm#17246](https://github.com/BerriAI/litellm/issues/17246) | proxy streaming **silently omits `tool_calls`** on text+function responses |
| [litellm#7364](https://github.com/BerriAI/litellm/issues/7364) | `stream_chunk_builder` drops `tool_calls` |
| [adk-python#4482](https://github.com/google/adk-python/issues/4482) | tool calls discarded when `finish_reason == "length"` |

Our gate is structural precisely because the model's tool calls are the mechanism: a silently dropped
`create_hold` is a **booking-correctness defect**, not a cosmetic one. These are silent-drop bugs, not
exceptions — the shape a green test suite hides.

Two more concrete blockers: `langchain-litellm` 0.7.1 requires `langchain-core>=1.6.1` and our lock
pins **1.6.0** (a one-patch bump, but the install fails until it happens); and
[langchain-litellm#222](https://github.com/langchain-ai/langchain-litellm/issues/222) reports reasoning
blocks leaking into outbound requests as `DeepSeek 400: unknown variant 'reasoning'` **with silent
context loss** — which lands squarely on the model we run evals against. A Rust/PyO3 port of the SDK
is also in flight (~Aug–Dec 2026) whose parity promise covers bytes, not Python object shapes.

**Ruled out** — recorded so they are not re-researched: **Portkey** (acquired by Palo Alto Networks,
last push 2026-05-25), **Helicone** (acquired by Mintlify, maintenance mode, feature development
ended), **RouteLLM** (dead — last push 2024-08-10), **aisuite** (commits continue but releases lag
badly; no Bedrock depth), **any-llm** (active, but **no Bedrock support** — misses our primary
provider). **OpenRouter** works and is now reachable via `langchain-openrouter`, but it inserts a
third party into the data path, which our PII-egress posture (§5.4) should decide deliberately rather
than by convenience. **Bifrost** (Apache-2.0, Go, ~11µs overhead) is the right answer *if* we ever
want a gateway — but it is a service to deploy, not a Python dependency, so it is a different
decision from this one.

### The realtime half — a different answer, and the trap

**Do not route realtime through a connector.** LiteLLM's proxy does advertise `/v1/realtime`
WebSocket support across OpenAI, Azure, xAI, Gemini and Nova Sonic — which is exactly why this needs
stating explicitly, because it looks like it solves §4.

Three reasons it does not:

1. **It is the Proxy, not the SDK.** Using it means deploying and operating a Python WebSocket server
   *inside the audio path* — adding a hop to the one budget this entire document exists to defend.
2. **Open defects on that path**: [litellm#18456](https://github.com/BerriAI/litellm/issues/18456)
   (auth headers ignored during the WebSocket handshake — 403 while the same key works over HTTP) and
   [litellm#8828](https://github.com/BerriAI/litellm/issues/8828) (realtime crash, close code 1011).
   Realtime observability is also degraded by default: only `session.created`, `response.create` and
   `response.done` are logged, "to prevent requests from being dropped."
3. **Pipecat already is the realtime abstraction** — it is what §3 and §4 are built on.

**But Pipecat's realtime abstraction is much weaker than its text one, and §4 should say so.** Measured
by reading the installed package, the realtime services are not interchangeable subclasses — they are
bespoke implementations:

| Service | Lines |
|---|---|
| `google/gemini_live` | 2,137 |
| `aws/nova_sonic` | 1,751 |
| `openai/realtime` | 1,376 |
| `xai/realtime` | 1,043 |
| **`azure/realtime`** | **71** |

Azure is 71 lines because it is a true `base_url` subclass of `OpenAIRealtimeLLMService`. xAI is
1,043 lines despite being "OpenAI-Realtime-compatible", and hardcodes
`model="grok-voice-think-fast-1.0"` — the deprecated 1.0 already flagged in §4.

**The dividing line is wire-protocol compatibility with OpenAI Realtime, not vendor branding.**
`OpenAIRealtimeLLMService` takes `base_url` and `api_key` as ordinary constructor arguments
(`services/openai/realtime/llm.py:242`), so any OpenAI-Realtime-wire-compatible endpoint is a config
change. Anything else is a four-figure-line vendor integration. **A vendor swap is cheap in the text
lane and expensive in the realtime lane** — which strengthens §4's recommendation to build against
one realtime vendor and treat the others as genuine migrations, and is the real reason the "lost STT
failover" trade in §7 has no cheap fix.

### Recommendation

1. **Adopt `init_chat_model` as the provider seam** and retire the hand-rolled `_KEYED_PROVIDERS`
   registry. Zero new dependencies, deletes ~66 lines of config, unifies `bedrock_endpoint` and
   keyed providers into one dispatch, and makes `ollama` / `openrouter` one-line adds.
   `tests/unit/test_model_endpoint.py` (289 lines) is the existing safety net for that change.
2. **Fix the caching bug as part of it** — gate on the resolved provider, not `bedrock_endpoint`.
3. **Use `configurable_fields` for §6 escalation** — per-turn provider selection through the
   `RunnableConfig` that already carries the `Principal`.
4. **Defer LiteLLM.** Add it only when we actually want fallbacks/budgets/cost tracking, and gate
   adoption on tests asserting tool calls survive streaming, parallel calls, and
   `finish_reason == "length"`. Keep the native Bedrock path for anything structural.
5. **Keep Pipecat as the realtime abstraction.** Do not put a proxy in the audio path.

**Decision 6 for §8:** does the provider seam move to `init_chat_model` before or after the realtime
work? It is independent of the fast/slow decision and worth doing either way — which makes it the
one item here that does not need this ADR to be accepted.

## 7. Change surface and effort

Line counts below are measured, not estimated: 4,406 lines in `transport/` (13 modules); 348 tests
across 21 `test_transport_*.py` files (10,215 lines).

### Survives untouched — ~7,700 lines

`capacity.py` (311), `permission.py` (278), `credentials.py` (172), `bridge.py` (232),
`session.py` (~494), most of `runner.py` (~700 of 793 — WebRTC signalling, admission, drain,
duration cap, lifespan), most of `rtvi.py` (~265 of 278), **all of `brain/` (2,340)**, **all of
`tools/` (1,586)**, and `api/` (~1,357).

That the brain and tools are untouched is the design working as intended — `docs/VOICE.md:193-201`
already asserts *"`brain/` is not touched by the voice build."*

### Dies or is bypassed — ~1,540 lines

| Component | Lines | Note |
|---|---|---|
| `transport/stt.py` | **542, all** | `DeferredConnectSTT` (137) existed solely to stop two STT sockets opening; one connection deletes the problem. **Deleted 2026-09-30.** |
| `transport/turn_signal.py` | ~185 of 213 | **Keep ~28 lines as a mic gate** — see below |
| `transport/bridge_processor.py` | ~430 of 1,021 | Holding-ack phrase bags (168), `_PhraseBag` (52), watchdog (60), sentence chunking (~50). **Deleted whole 2026-10-12**; the phrase bag moved to `transport/phrases.py` for the realtime acks. |
| `transport/pipeline.py` | ~370 of 419 | `default_stages` vendor construction (150). **Deleted 2026-10-12.** |
| Config settings | 10 of 20 | `elevenlabs_*`, all ack phrases, spoken cap, turn-stop timeout (the STT-fallback key already removed 2026-09-30). **Removed 2026-10-12**, with `voice_realtime_enabled`. |

**Lost capability, not merely replaced: in-session STT vendor failover (FR-012/FR-013/FR-031).**
When this was written, the cascade failed over from ElevenLabs to a second STT vendor automatically.
One realtime endpoint has no fallback — if it dies mid-call, the call dies. ADR-0014 accepted that
(voice degrades to text, the documented story), and on 2026-09-30 the cascade's failover was
removed too, with its second vendor: the cascade now runs ElevenLabs STT alone. On 2026-10-12 the
cascade itself was removed, so realtime has no in-process fallback of any kind.

**`api/__init__.py:481-535` buffering stays — and gets easier.** Because the slow lane is now
off the critical path, the tool handler can simply **await the full SSE stream to `done` and return
one text blob**, which makes buffering trivially correct and removes the "model narrates a partial
answer then contradicts itself" failure for no latency cost.

### New — ~490 lines

Realtime session + context management (~200), the gate-answer tool and its failure-mode
mitigations (~250), a credential-expiry watcher (~40, modelled directly on the existing
`_end_at_duration_cap` poller at `runner.py:351-383`).

### Rewritten — ~725 lines

`pipeline.py` → realtime stage (~200); `bridge_processor.py` → **async tool handler** (~400 — a
different shape, so expect rewrite-with-copy-paste, not refactor); `rtvi.py::push_confirm` (~15 —
`TTSSpeakFrame` is a cascade primitive with no realtime equivalent); `telemetry.py` segments (~60);
`runner.py` greeting/notice/stage construction (~50).

### Tests — ~72% survive

| Bucket | Tests |
|---|---|
| Delete | ~30 (`test_transport_stt_failover.py` 16, most of `turn_signal` 14) |
| Rewrite | ~85 (bridge_processor ~25, pipeline ~11, spoken_summary ~11, voice_config ~11, hangup ~7, telemetry ~6, barge_in ~5, gate_resume 4, e2e ~10) |
| Survive | ~250 — including **all 20 of `test_gate.py`** |

`test_gate.py` is the safety net for the whole migration: `test_spoken_yes_commits_identically_to_a_tap`
proves INV-011 regardless of front-end. `test_transport_barge_in.py`'s interrupted-turn tests pin F8
and must be re-expressed, never dropped.

### Deployment

Secrets: drop the cascade's speech-vendor keys (ElevenLabs; the STT-fallback key is already gone
from the code as of 2026-09-30, the ElevenLabs keys as of 2026-10-12 — the code ignores them, the
`voice_config` secret still has to lose them by hand), add one OpenAI key (**or none for Bedrock — task-role IAM**). ⚠️ **Deploy-ordering hazard:** the fail-fast validator (`config/__init__.py:704-712`) means a
rolling deploy with mismatched image/secret versions crash-loops. Sequence: add new keys → deploy →
remove old. Or flip `CONCIERGE_VOICE_ENABLED=false` across the swap.

**Per-session cost inverts.** Silero VAD (~13 MB/session) is the entire basis of the 90-session cap;
server-side VAD removes it, and `onnxruntime` leaves the image. Memory almost certainly stops
binding — the new ceiling is network I/O or **the vendor's own concurrency limit, which no amount of
ECS scaling fixes**. `voice_max_concurrent_sessions` must be re-derived; the blocked load test (#26)
becomes *more* urgent, not less.

**NAT egress rises ~4×** — full-duplex 24 kHz PCM crosses NAT for the whole call, vs today's
one-way-while-held. Computed: ~0.35 GB per session-hour, ~31 GB/hour at 90 concurrent ≈
**$1.40/hour at $0.045/GB**. Real, but ~3% of model spend — a line item, not a blocker.
**Bedrock would eliminate it entirely** via the already-coded `bedrock-runtime` VPC endpoint
(`DEPLOYMENT.md:66`), keeping audio in-VPC.

**The latency budget in `docs/VOICE.md:125-139` becomes obsolete** and must be restated: fast lane
~300–500 ms end-to-end, slow lane 5–15 s off the critical path.

### Effort: roughly 8–11 weeks

Delete ~3 days · rewrite ~3–4 weeks · new ~2–3 weeks · tests ~2 weeks · infra ~1 week.
**§5.1 (the confirm gate) is the critical path and the only item carrying booking-safety risk.**

Three decisions move this estimate more than anything else:
1. **Keep Pipecat.** It preserves ~2,000 lines (SmallWebRTC transport, RTVI, PipelineTask). Dropping
   it adds ~4 weeks and rebuilds WebRTC signalling for no gain.
2. **Keep push-to-talk as a mic gate** — ~28 lines, preserves FR-016, eliminates the entire echo
   failure class (§5.5), and needs **no `squoot_ios` change**.
3. **OpenAI vs Bedrock** — infra-cheaper vs capability-complete (§4).


## 8. Open decisions

Research settled most of what was open. Five real decisions remain:

1. **Is this the right fix at all?** Our own SC-001 measurement identifies **streaming the final
   agent pass** as an independent, much cheaper fix for the same silence — never specified, out of
   scope in its own doc. The ADR must compare against it. Provisional read: streaming fixes *silence*;
   fast/slow additionally buys *conversational presence* and makes deep-tier escalation affordable.
   But that is an argument to be made, not assumed.
2. **Push-to-talk: keep as a mic gate?** ~28 lines, preserves FR-016, eliminates the entire
   echo-into-the-gate failure class (§5.5), and needs **no `squoot_ios` change**. Recommend yes.
   Saying no is what makes Nova Sonic viable — that is the actual trade.
3. **Vendor.** OpenAI is the only one that works today (§4). Gemini 2.5 is ~10× cheaper with
   arguably better async semantics but is preview + API-key-only. Nova Sonic needs an AWS quota
   escalation — **file it now regardless**, it costs nothing and takes weeks.
4. **Reconciling with `fast-deep-lane-routing` (#69).** Supersede, absorb, or run Phase 1 first?
   Its three measurement defects (§6) should be fixed either way — they are minutes of work and they
   change what its decision means.
5. **Scope of the preload.** Research says preload identity + stable preferences, **never
   availability or prices**. `LearnedMemory` is an unimplemented Protocol, so even "preferences" is
   net-new work. Ship v1 with identity + bookings only?

## 8b. What the research settled (no longer open)

- **Per-principal tool arrays** — a non-problem. The fast agent gets 2–3 lane-routing tools,
  identical for every caller; all RBAC stays in the brain (§5.3).
- **The confirm gate can stay authoritative** — the Realtime service still emits the caller's
  verbatim `TranscriptionFrame`, so `classify_confirmation` classifies real words (§5.1).
- **Observability is solved** — Pipecat OTel adapts to realtime services and exports to Langfuse.
- **Progress streaming is not available** — no realtime provider accepts streamed intermediate tool
  results, only the final one. Design for one result per delegation.
- **The AST guard is passable** but `{"role": "system"}` collides; extend it rather than dodge it.


## 9. Verification approach

Whatever is built must be proven on a **real call**, not just tests — this repo has a documented
history of green suites missing live voice defects (`docker-compose.dev.yml`; `:8090` runs as a
host process on macOS). The decisive measurement is **fast-lane time-to-first-audio reported
separately from slow-lane completion time**; the existing four-segment telemetry
(`transport/telemetry.py:118-136`) cannot see a turn the fast agent answers alone, so it needs a
counterpart. Run `uv sync --extra dev --extra voice` — without the voice extra, 25 transport modules
fail at collection and the suite aborts while looking green.
