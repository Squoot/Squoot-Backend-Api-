"""#270: a gate answer says the voice stage records it only when the call has a history writer.

``submit_gate_answer`` is not a delegation, so the brain is told another way that the voice stage
writes the turn's history. Told so on a call with no writer, nobody writes it and the turn is
missing from the conversation. The claim now follows the writer the pipeline was given.
"""

from __future__ import annotations

from typing import Any

import pytest

from concierge.transport.gate_answer import VerbatimTranscriptTracker, resume_gate

from .test_location_chain import _capture_realtime_registrations, _CapturingBridge


async def _resume(tracker: VerbatimTranscriptTracker) -> dict[str, Any]:
    bridge = _CapturingBridge()
    await resume_gate(
        bridge=bridge,  # type: ignore[arg-type]
        session_id="s1",
        bearer_token="t",
        tracker=tracker,
        user_location=None,
        verbatim_answer="yes",
    )
    return bridge.calls[0]


async def test_a_call_with_a_history_writer_says_the_voice_stage_records_the_answer() -> None:
    assert (await _resume(VerbatimTranscriptTracker(history_recorded=True)))[
        "history_recorded"
    ] is True


async def test_a_call_with_no_history_writer_leaves_the_answer_to_the_brain() -> None:
    assert (await _resume(VerbatimTranscriptTracker(history_recorded=False)))[
        "history_recorded"
    ] is False


@pytest.mark.parametrize("writer", [True, False])
async def test_the_realtime_stages_set_it_from_the_writer_they_were_given(
    monkeypatch: pytest.MonkeyPatch, writer: bool
) -> None:
    pytest.importorskip("aiortc")
    from .test_transport_pipeline import _realtime_stages

    captured = _capture_realtime_registrations(monkeypatch)
    await _realtime_stages(monkeypatch, card_sent=(lambda _payload: None) if writer else None)

    assert captured["submit_gate_answer"]["tracker"].history_recorded is writer
