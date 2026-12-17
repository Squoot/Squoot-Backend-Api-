"""Voice stage seam (see ``docs/VOICE.md``, ``docs/VOICE-REALTIME.md`` and ADR-0014).

The text concierge (``api/``) drives the brain directly. The voice stage is a **separate Pipecat
pipeline** (its own container/ECS service) that is pure input/output — it holds no reasoning, no
booking tools, and no identity logic (INV-014):

    WebRTC (SmallWebRTC ⇄ Pipecat iOS SDK, RTVI)
      → Silero VAD → push-to-talk turn signal (#21 — control release is end-of-turn, no inference)
      → OpenAI Realtime fast agent (speech in, speech out)
          └─ ask_the_concierge / submit_gate_answer → brain bridge: POST /v1/chat (SSE, user JWT
             forwarded — same contract as text)
      → WebRTC out

Spoken confirmations are classified by the brain's gate-resume step, never here. The STT → brain
→ TTS cascade (ADR-0012) this package first hosted was removed on 2026-10-12.

``bridge.py`` (#3) is a transport-agnostic ``POST /v1/chat`` SSE client (``BrainBridge``),
independent of Pipecat, so the pipeline assembly can consume it without this package depending on
``pipecat-ai`` at import time.

``pipeline.py`` assembles the pipeline: a builder (``build_pipeline``) that takes injectable stage
instances (``PipelineStages``) so every stage stays independently swappable, plus a real-vendor
factory (``realtime_stages``) that is the only place a concrete vendor class gets constructed.
"""

from __future__ import annotations

from concierge.transport.bridge import (
    BrainBridge,
    BridgeEvent,
    EventType,
    StreamDropped,
)
from concierge.transport.pipeline import PipelineStages, build_pipeline, realtime_stages

__all__ = [
    "BrainBridge",
    "BridgeEvent",
    "EventType",
    "PipelineStages",
    "StreamDropped",
    "build_pipeline",
    "realtime_stages",
]
