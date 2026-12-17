# ADR-0005 — Voice foreground deferred, seamed

**Status:** Superseded by [ADR-0012](0012-voice-stage-pipecat-cascade.md) (2026-07-16; originally Accepted 2026-06-23)
**Deciders:** AI concierge track
**Relates:** platform D1.1/D1.13, ADR-0001, ADR-0002

## Context

The voice foreground is the one place the two plan docs genuinely disagree, and picking it is not
needed to prove the brain (ADR-0002). Two candidates, with a load-bearing difference:

- **Cascade (STT → LLM → TTS)** — e.g. Pipecat, or LiveKit Agents with our LangGraph brain as the
  overridden `llm_node()`. Keeps our graph, tools, and confirm-gate **in the loop**.
- **Speech-to-speech** — e.g. OpenAI Realtime / Gemini Live. Lower latency, but the single
  multimodal model **becomes** the brain, so we would **lose** the LangGraph graph, the tools, and
  the structural confirm-gate.

"One portable brain, pluggable transport" is an established, framework-supported pattern (the
`llm_node` override / a Pipecat processor is the documented seam).

## Decision

**Defer** the voice-foreground technology pick to P3 and keep `src/concierge/transport/` as a thin
adapter seam. Whichever is chosen, the **action protocol** (`show_provider`/`show_slot`/
`confirm_booking` out; `tapped`/`user_confirmed` in) and the user-scoped tools are unchanged — the
brain is portable. The integration contract for a cascade foreground is the `llm_node` override.

**Constraint recorded now:** a speech-to-speech foreground is only acceptable if it still routes
reasoning + side-effects through our brain and gate; a topology that replaces the brain is
incompatible with ADR-0008 and must not be chosen by default.

## Alternatives considered

- **Commit to LiveKit + OpenAI Realtime now (the locked D1.1 path)** — front-loads the latency
  risk and would, in its pure speech-to-speech form, discard the architecture. Deferred, not
  rejected — it remains a candidate *as a cascade* (Realtime STT/TTS around our brain).
- **Commit to Pipecat cascade now** — reasonable, but no reason to lock the transport before the
  brain is proven. Deferred.

## Consequences

- **+** The brain ships and iterates without waiting on an audio stack; the pick is a bolt-on.
- **+** Latency budget (< ~1s first audio, LLM TTFT 200–400ms) is documented as a hard constraint on
  the voice path → fast tier + streaming, heavy tool work off the critical path (ADR-0010).
- **−** The #1 open decision stays open; it blocks iOS transport wiring but nothing before it.

## References

- `src/concierge/transport/` (adapter seam, docstring-only)
- LiveKit Agents node override docs; Pipecat pipeline docs
- `docs/ARCHITECTURE.md §7` (voice)
