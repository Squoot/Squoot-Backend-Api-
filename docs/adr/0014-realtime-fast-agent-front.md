# ADR-0014 — A realtime fast agent owns the conversation; the brain keeps the work

**Status:** Accepted (2026-09-03)
**Deciders:** AI concierge track (user decision, 2026-09-03)
**Amends:** `_spec/CONSTITUTION.md` **P6**; `voice-pipeline` **INV-001** (see *Amendments* below)
**Distinguishes:** [ADR-0012](0012-voice-stage-pipecat-cascade.md) (which rejected speech-to-speech
as "making the multimodal model the brain" — that is not what is adopted here)
**Resolves:** [ADR-0005](0005-voice-foreground-deferred.md)'s open door ("Deferred, not rejected …
only acceptable if it still routes reasoning + side-effects through our brain and gate")
**Supersedes:** [ADR-0012](0012-voice-stage-pipecat-cascade.md) as of 2026-10-12, when the cascade was removed (see *Note (2026-10-12)* below)
**Relates:** ADR-0001, ADR-0008, ADR-0010, ADR-0011

## Context

### The measured problem

The LangGraph brain sits inside the audio critical path. On a real call on 2026-08-25, eleven turns
took **3, 3, 3, 6, 8, 12, 15, 23 and 24 seconds** (recorded at `transport/bridge_processor.py:157-165`).
An earlier call on 2026-08-24 recorded *"13-15 seconds from the caller finishing to the first spoken
word, four times in one conversation, with nothing heard in between."* The budget in `docs/VOICE.md`
§5 is **under about one second to first audio**.

Every mitigation so far has been filler. `voice_holding_ack_after_seconds` has been retuned twice —
30s → 1.5s → 4.0s — and its docstring records both failure directions: lowered after a caller sat
through 13-15s of silence four times over, raised again when a 6s median fired the holding phrase on
all eleven turns, three of which answered about a second later. **We are tuning an apology.**

### Why the latency is structural, not incidental

`fast-deep-lane-routing/sc-001-decision.md` measured the decomposition on live models:

```
turn_seconds  ≈  1.4s  +  output_tokens / 70
```

A 10.3× spread in output tokens produced an 8.9× spread in wall time, at throughputs within 16% of
each other across three structurally different scenarios. There is no third term. Crucially, **the
prize is concentrated in one pass**: in `cancel_with_confirm_gate` a single 56.84s pass emitting
4,198 tokens was **60% of the whole turn**; in `waitlist_join_with_confirm_gate` a 59.96s final pass
was **59%**. Two independent scenarios, same shape — one dominant generation at the end.

This is the decision's central fact, and it cuts in **both** directions. It is what makes streaming
attractive, and it is also why streaming alone is not sufficient. Both are treated below.

## Decision

**A realtime speech-to-speech model (the "fast agent") owns the conversation; the LangGraph brain
(the "slow agent") keeps doing the work, reached behind an asynchronous tool call.**

1. **The vendor is OpenAI Realtime (`gpt-realtime-2.1`), single-vendor and deliberate.** It is the
   only candidate clearing every hard requirement — asynchronous tools, turn detection disableable
   for push-to-talk, interruption, 60-minute sessions, GA, no account blocker. Alternatives and their
   specific blockers are recorded in `realtime-voice-front/references.md`.
2. **The fast agent holds no tool that commits.** Its declared array contains two lane-routing tools
   — delegate, and answer-an-armed-gate — and nothing from `SIDE_EFFECTING_TOOLS`
   (`tools/__init__.py:295`). The commit path is unreachable from it by construction.
3. **The gate is untouched and still resolves on the caller's verbatim words.** The Realtime service
   emits the caller's own `TranscriptionFrame` (`services/openai/realtime/llm.py:975-989`), so
   `classify_confirmation` (`brain/graph.py:322`) sees real speech, never a model paraphrase.
4. **Tool execution stays in our process.** Pipecat's `register_function`
   (`services/llm_service.py:747`) declares tools to the vendor but executes handlers locally, so the
   capability/tool seam and RBAC remain ours.
5. **`brain/` and `tools/` are not modified** — 4,183 lines untouched.
6. **The cascade remains the default** until the realtime path is proven on a real call.

### Phasing

- **Phase 1** — the fast agent owns the conversation: greeting by name from a preload of identity +
  upcoming bookings (never availability or prices), push-to-talk preserved, no brain delegation. Ships
  and is verifiable standalone.
- **Phase 2** — one asynchronous delegation tool plus the gate-answer tool.

## Alternatives considered

### A. Streaming the final agent pass — the cheaper competing fix

`realtime-voice-front` Assumption **A5** requires this comparison be recorded rather than assumed
away. It was researched against the code, and the finding is **not** the one the framing invites.

**What streaming would fix.** Per SC-001, the caller today waits for the final pass to *complete*,
not for its first token. On `cancel_with_confirm_gate` that is ~57s versus ~1.4s to first word. On
the dominant-pass arithmetic alone, streaming looks like the larger single win, and it is the honest
starting point of this comparison.

**Why it is not free — and this is the decisive finding.** The buffering it would have to remove
exists for a **correctness** reason, documented in place at `api/__init__.py:513-519`:

> *"A provider streams a reply's text BEFORE the tool call that follows it (DeepSeek does exactly
> this), so text that looks answer-like right now may turn out to be preamble one delta later.
> **Emitting on arrival is unrecoverable once it reaches TTS** — the caller has already heard it."*

The suppression logic (`api/__init__.py:492-508`) is load-bearing for the same reason: a turn loops
`agent → gate → agent` once per tool round, and streaming the preamble narrates every internal step
aloud. The 2026-08-21 transcript **spoke five such fragments before saying anything useful**. The
accumulated-chunk test exists precisely because a per-delta test lets the first fragments through
before the tool call appears.

So streaming the final pass is not a matter of deleting a buffer. It requires knowing, **before** the
first token reaches TTS, that the pass now beginning will call no tools — which is not known until
the pass ends. `route` (`brain/graph.py:670-675`) decides *after* the whole `AIMessage` returns; no
mid-generation signal exists. The available shapes are all real work: a speculative emit with no
recall path (unacceptable — TTS is one-way), a structural pre-commitment that the final pass is
answer-only, or a two-model arrangement where something else decides. The last is this ADR's design.

**A second safety property rides on the same buffer.** `_side_reply` drops a reply that claims
completion while a hold is still pending (`brain/graph.py:854-865`) — a *structural* backstop, not a
prompt rule, added after 2026-08-21 when the model said *"That's confirmed — your haircut is booked"*
against **zero commits**. That interception is only possible because the text is held before it
reaches TTS. Any streaming design must preserve an equivalent guard, which is more than a
buffer-removal.

**Change surface, measured.** `api/__init__.py` is 732 lines and the streaming/suppression path is
its most intricate region; `brain/graph.py` (1,037 lines) calls `model.ainvoke` at `:664` and `:837`
and would need `astream` plus a tools-or-not verdict earlier than it currently exists. Affected
tests include `test_api.py`, `test_deliberation_guard.py`, `test_transport_barge_in.py`,
`test_hangup_signal.py`, `test_context_trimming.py`. **This is not the cheap fix it appears to be**,
and unlike the realtime path it modifies `brain/` — the one boundary this repo has held since
`docs/VOICE.md:193-201`.

**What streaming still would not buy.** Streaming fixes *silence*. It does not deliver conversational
presence: the caller still cannot interject and be understood while work proceeds, the agent cannot
keep talking *during* a tool run, and deep-tier escalation stays unaffordable because its cost is
still paid in the caller's ear. `fast-deep-lane-routing` names streaming as an independent fix for
the same silence — independent being the operative word.

**Disposition: complementary, not competing — and not a prerequisite.** Streaming remains a
legitimate, separately-specifiable improvement to the text path, where the same buffering delays a
typed reply and no realtime front exists. It is **not** superseded by this ADR. It is not adopted
*first* because it is more invasive than assumed, touches the protected boundary, and does not
address the presence problem that motivates this work.

### B. Keep tuning the cascade

Rejected by measurement. `voice_holding_ack_after_seconds` has been retuned twice with the docstring
recording failure in both directions. A well-tuned cascade reaches ~500ms voice-to-voice
(Daily/Pipecat) — but ours cannot, because the brain is in the path. Our problem is 3–24s of silence,
not 500ms of latency.

### C. A second realtime vendor for in-session failover

Rejected as having no cheap implementation. Measured in the installed package, realtime services are
not interchangeable subclasses: `gemini_live` 2,137 lines, `nova_sonic` 1,751, `openai/realtime`
1,376, while `azure/realtime` is **71** only because it is OpenAI-wire-compatible. The dividing line
is wire-protocol compatibility, not branding. Rebuilding failover means replaying session context
into a second vendor. See Consequences.

### D. Naive speech-to-speech adoption (what ADR-0012 rejected)

Rejected here too, and this ADR does **not** reverse ADR-0012. ADR-0012 rejected making "the
multimodal model the brain, discarding the graph, tools, and structural gate." This design discards
none of them: the graph keeps every tool, RBAC stays in `capabilities.*`, and the gate is
strengthened — the fast agent holds no committing tool *at all*, where the cascade's brain does hold
them behind the gate. `b2b-ui-actions/references.md`'s objection that Realtime "would move tool
execution to the vendor and bypass the capability/tool seam" is correct about naive adoption and does
not apply: `register_function` executes handlers in our process.

### E. LiteLLM as a realtime proxy

Rejected: it puts a Python WebSocket server *inside* the audio path — a hop against the one budget
this work exists to defend — and carries open auth/crash defects on that path. Pipecat already is the
realtime abstraction.

## The dissenting view, answered

Recorded because it comes from the authors of this stack and A7 requires an answer.

- **Daily/Pipecat:** speech-to-speech models *"do not follow instructions or call tools as reliably
  as text-mode LLMs."*
- **Sierra:** *"you still can't make an API call to a system of record with voice tokens."*
- **OpenAI's own voice-agents guide** recommends the chained pipeline for *"approval-heavy flows"* —
  which a booking gate is.

**The answer is structural, not a rebuttal.** We concede the premise: tool-calling reliability *is*
worse. That is exactly why the fast agent is given **no tool that can commit** (INV-001), an
**identical tool array for every caller** (INV-005), and **no identity** (INV-004) — and why every
write still passes the two-phase gate resolved on verbatim words (INV-002/INV-003). The design does
not depend on the speech model following instructions; where it fails, it fails into silence or a
re-ask, never into an unconfirmed write. Sierra's objection is answered by the same seam: no API call
to a system of record is made from voice tokens — it is made by our handler, in our process, behind
our gate.

τ-bench's booking-domain finding that **27–78% of reported successes are "corrupt successes"** —
measured on *text* models, which follow instructions better — is why FR-005 preloads no prices or
availability, FR-018 speaks readback verbatim from a backend string, and INV-006 admits operational
facts only as tool results.

## Amendments

### `_spec/CONSTITUTION.md` P6

P6 currently fails any spec giving a front end "its own reasoning path, its own tool catalog, or a
shortcut around the brain's gate." This feature does the first two and not the third — and the third
is the clause that protects correctness. P6 is **narrowed to what is load-bearing**:

> A front end holds **no tool that commits a side-effect, no identity, and no
> permission-enforcement logic, and never bypasses the brain's confirm gate.**

The one-brain principle is unchanged: text and voice still drive the same LangGraph brain through the
same conversation contract, and all reasoning that *acts* remains in it.

### `voice-pipeline` INV-001

Same narrowing, for the same reason. **INV-002 (the gate) is untouched** and remains the invariant
that makes this safe.

## Consequences

- **+** The caller is spoken to continuously; latency stops being user-facing.
- **+** The gate is *strengthened*: the fast agent holds no committing tool at all.
- **+** `brain/` and `tools/` are untouched — the boundary `docs/VOICE.md:193-201` asserts.
- **+** Deep-tier escalation becomes affordable, because slow-lane time is no longer heard.
- **+** ~1,540 lines of cascade machinery (including all 542 of `transport/stt.py` and the holding-ack
  phrase bags) are deleted rather than maintained.
- **−** **In-session STT vendor failover is lost** (alternative C). Today ElevenLabs→Deepgram failover
  is automatic; one realtime endpoint has none. Accepted: the documented fallback is degrading to
  text, which `voice-pipeline` INV-005 already requires.
- **−** **Cost roughly doubles**: ~$0.049/min vs ~$0.023/min for the cascade ($485 vs $230 per 1,000
  ten-minute calls). `gpt-realtime-mini` at ~$0.016/min is the lever if the quality holds. Audio is
  re-sent every turn, so cost grows superlinearly with session length.
- **−** **A new vendor dependency and a new PII egress path** to a speech vendor, governed by the
  existing `concierge-pii-egress-controls` regime (A6), not a second ad-hoc path.
- **−** **The per-instance session ceiling must be re-derived.** Silero VAD (~13 MB/session) is the
  entire basis of the current 90-session cap and moves server-side. The load test is already blocked
  (#26); this makes it more urgent.
- **−** Tool-calling reliability is worse than text-mode, defended structurally rather than by prompt.
- **⚠ Deploy-ordering hazard:** the fail-fast validator (`config/__init__.py:704-712`) means a rolling
  deploy with mismatched image/secret versions crash-loops. Sequence: add new keys → deploy → remove
  old, or flip `CONCIERGE_VOICE_ENABLED=false` across the swap.

## Open items carried forward

1. **`voice_max_concurrent_sessions` re-derivation** (A4) — resolved as **after** Phase 1 rollout, not
   before: Phase 1 is demonstrable on a single real call (SC-007), and the load test is blocked on #26
   independently. Phase 2 must not roll out to production capacity until it is measured.
2. **The `init_chat_model` provider-seam migration** and the latent prompt-caching defect
   (`docs/VOICE-REALTIME.md` §6c) — independent of this decision, worth doing either way, explicitly
   out of scope.
3. **Streaming the final agent pass** — not superseded; specifiable separately for the text path.

## Note (2026-10-12) — the cascade is removed; realtime is the only pipeline

Decision item 6 ("the cascade remains the default until the realtime path is proven") has run its
course: the realtime path was proven on real calls and has been the only one in use since
2026-09-30. The cascade (ADR-0012, now superseded), its ElevenLabs STT/TTS, the
`voice_realtime_enabled` selector and the cascade-only tuning knobs are removed from the code. A
voice service outside dev now fails fast without `CONCIERGE_REALTIME_API_KEY` instead of the
ElevenLabs keys. Two cascade-only behaviours went with it: RTVI action cards with tap-to-confirm
(confirmation is spoken on realtime) and the configurable holding-ack processor and its
`CONCIERGE_VOICE_*_ACK_*` knobs (realtime keeps its own wait and opening acks, `transport/realtime.py`).

## References

- `_spec/features/realtime-voice-front/` — the spec this ADR unblocks
- `docs/VOICE-REALTIME.md` — full design analysis, vendor comparison, change surface, cost
- `_spec/features/fast-deep-lane-routing/sc-001-decision.md` — the `1.4s + tokens/70` decomposition
- `api/__init__.py:492-519` — the buffering/suppression correctness constraint (alternative A)
- `tools/__init__.py:295` — `SIDE_EFFECTING_TOOLS`, the frozenset INV-001 is asserted against
- `brain/graph.py:322` — `classify_confirmation`, why verbatim words are load-bearing
- Talker-Reasoner — [Google DeepMind, NeurIPS 2024 Workshop](https://arxiv.org/abs/2410.08328)
- Chat-Supervisor — [openai/openai-realtime-agents](https://github.com/openai/openai-realtime-agents)
- ConvFill — [arXiv 2511.07397](https://arxiv.org/pdf/2511.07397) (7.4×–19.1× latency, accuracy within 0–6.3%)
- τ-bench booking domain — [arXiv 2603.03116](https://arxiv.org/abs/2603.03116)
- [Daily/Pipecat, June 2025](https://www.daily.co/blog/advice-on-building-voice-ai-in-june-2025/) · [Sierra](https://sierra.ai/blog/constellation-of-models) — the dissent
