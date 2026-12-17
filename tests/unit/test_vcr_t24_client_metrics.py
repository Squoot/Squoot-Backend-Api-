"""Client metrics on the call's trace, allowlisted and bounded (voice-connection-resilience T-24).

The iOS client sends an RTVI client message ``client_metrics`` ``{events: [...]}`` over the data
channel. Each event has the agreed shape ``{v, type, kind?, trigger?, outcome, status?, duration_ms,
gap_ms?, attempts?, candidate?, network, t}`` (iOS ``references.md`` § Metrics event): ``type`` is
the event's name, ``kind``/``trigger``/``outcome``/``candidate``/``network`` are enumerated,
``v``/``status``/``duration_ms``/``gap_ms``/``attempts``/``t`` are numeric.

The call's trace is its recorder (``observability/call_flow.py``): the one
:class:`~concierge.observability.conversation_log.ConversationRecorder` the runner builds per call,
under the call's id, that already carries the call's start and its termination. A metrics message
reaches it as a ``client_metrics`` step whose ``events`` field lists the kept events.

Driven through the real assembly: ``realtime_stages`` + ``build_pipeline`` in a ``PipelineWorker``
(which prepends Pipecat's own ``RTVIProcessor``), the message arriving as the raw RTVI envelope the
data channel delivers. The vendor's websocket is stubbed; nothing reaches the network.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
from collections.abc import Callable
from typing import Any

import pytest
from pipecat.frames.frames import EndFrame, InputTransportMessageFrame
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection
from pipecat.workers.runner import WorkerRunner

from concierge.observability.conversation_log import ConversationRecorder
from concierge.transport.bridge import BrainBridge
from concierge.transport.pipeline import build_pipeline
from tests.unit._helpers import RecordingConversationLog, binding_for_tests

CALL_ID = "SmallWebRTCConnection#3-0a1b2c3d4e5f60718293a4b5c6d7e8f9"
"""Shaped like Pipecat's own connection id (``<name>#<n>-<hex>``)."""

FREE_TEXT = "Jane Doe on 12 Baker Street"
"""Words a client must never get onto the trace, whatever field carries them."""


# --- the real pipeline for one call --------------------------------------------------------------


class _FakeProbeConnection:
    async def __aenter__(self) -> _FakeProbeConnection:
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        return None

    async def close(self) -> None:
        return None


async def _stages(monkeypatch: pytest.MonkeyPatch, flow: ConversationRecorder) -> Any:
    """Real ``realtime_stages`` with the call's recorder, the vendor probe patched at the exact
    boundary it calls (``websockets.asyncio.client.connect``) and its connect/disconnect stubbed."""
    from unittest.mock import AsyncMock, MagicMock

    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    from concierge.transport.pipeline import realtime_stages

    monkeypatch.setattr(
        "websockets.asyncio.client.connect", lambda *_a, **_k: _FakeProbeConnection()
    )
    stages = await realtime_stages(
        session_id=CALL_ID,
        credential=binding_for_tests("tok"),
        realtime_api_key="rt-key",
        realtime_base_url="",
        realtime_model="gpt-realtime-2.1",
        bridge=BrainBridge("http://brain.test", client=AsyncMock()),
        webrtc_connection=MagicMock(spec=SmallWebRTCConnection),
        call_flow=flow,
    )

    async def _no_send(_event: Any) -> None:
        return None

    stages.realtime_llm.send_client_event = _no_send
    stages.realtime_llm._connect = AsyncMock()  # noqa: SLF001
    stages.realtime_llm._disconnect = AsyncMock()  # noqa: SLF001
    return stages


def _recorder(log: RecordingConversationLog) -> ConversationRecorder:
    """The call's trace, built the way ``runner.py`` builds it for a call."""
    return ConversationRecorder(
        log, service="voice", channel="voice", session_id=CALL_ID, user_id="u1", call_id=CALL_ID
    )


async def _run_call(stages: Any, drive: Callable[[PipelineWorker], Any]) -> PipelineWorker:
    worker = PipelineWorker(
        build_pipeline(stages), cancel_on_idle_timeout=False, params=PipelineParams()
    )

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await _rtvi(worker, "client-ready", "ready-1", {"version": "1.0.0"})
        await asyncio.sleep(0.05)
        await drive(worker)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.wait_for(asyncio.gather(runner.run(), _drive()), timeout=15)
    return worker


async def _rtvi(worker: PipelineWorker, kind: str, msg_id: str, data: Any) -> None:
    """One RTVI message as the data channel delivers it."""
    await worker.queue_frame(
        InputTransportMessageFrame(
            message={"label": "rtvi-ai", "type": kind, "id": msg_id, "data": data}
        ),
        FrameDirection.DOWNSTREAM,
    )


async def _client_message(worker: PipelineWorker, msg_id: str, t: str, d: Any) -> None:
    await _rtvi(worker, "client-message", msg_id, {"t": t, "d": d})


async def _send_metrics(worker: PipelineWorker, msg_id: str, events: list[dict[str, Any]]) -> None:
    await _client_message(worker, msg_id, "client_metrics", {"events": events})
    await asyncio.sleep(0.15)


# --- reading the trace back ----------------------------------------------------------------------


def _metrics_steps(log: RecordingConversationLog) -> list[dict[str, Any]]:
    return [record for record in log.records if record.get("event") == "client_metrics"]


def _events_on_trace(log: RecordingConversationLog) -> list[dict[str, Any]]:
    """Every metrics event the call's trace carries, in arrival order."""
    events: list[dict[str, Any]] = []
    for step in _metrics_steps(log):
        events.extend(step.get("events") or [])
    return events


def _attempt(t: int) -> dict[str, Any]:
    return {
        "type": "attempt",
        "kind": "first",
        "outcome": "ready",
        "duration_ms": 840,
        "candidate": "srflx",
        "network": "wifi",
        "t": t,
    }


# --- FR-039 --------------------------------------------------------------------------------------


async def test_tc050_client_metrics_land_on_the_calls_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-039 (TC-050): a ready call's ``client_metrics`` with 3 events puts the 3 events on that
    call's existing trace — its recorder, under its call id and stream."""
    events = [
        _attempt(0),
        {
            "type": "interruption",
            "outcome": "ended",
            "duration_ms": 3000,
            "network": "cellular",
            "t": 42_000,
        },
        {
            "type": "recovery",
            "kind": "restart",
            "trigger": "network_change",
            "outcome": "ready",
            "status": 200,
            "duration_ms": 2100,
            "gap_ms": 4300,
            "attempts": 1,
            "candidate": "relay",
            "network": "cellular",
            "t": 65_000,
        },
    ]
    log = RecordingConversationLog()
    flow = _recorder(log)
    stages = await _stages(monkeypatch, flow)

    async def drive(worker: PipelineWorker) -> None:
        await _send_metrics(worker, "metrics-1", events)

    await _run_call(stages, drive)

    steps = _metrics_steps(log)
    assert steps, "no client_metrics step reached the call's trace"
    for step in steps:
        assert step["call_id"] == CALL_ID
        assert step["session_id"] == CALL_ID
    assert {log.streams[log.records.index(step)] for step in steps} == {flow.stream}
    assert _events_on_trace(log) == events


# --- FR-072 --------------------------------------------------------------------------------------


async def test_tc094_trace_keeps_only_the_event_name_and_numeric_fields(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """FR-072 (TC-094): an event carrying a free-text field and an unknown field beside its name
    and numeric fields reaches the trace as its name and numeric fields only."""
    caplog.set_level(logging.DEBUG)
    sent = {
        "type": "recovery",
        "duration_ms": 2100,
        "gap_ms": 4300,
        "attempts": 2,
        "t": 65_000,
        "note": FREE_TEXT,
        "latitude": 51.5237,
    }
    log = RecordingConversationLog()
    stages = await _stages(monkeypatch, _recorder(log))

    async def drive(worker: PipelineWorker) -> None:
        await _send_metrics(worker, "metrics-1", [sent])

    await _run_call(stages, drive)

    assert _events_on_trace(log) == [
        {"type": "recovery", "duration_ms": 2100, "gap_ms": 4300, "attempts": 2, "t": 65_000}
    ]
    trace = json.dumps(log.records, default=str)
    assert FREE_TEXT not in trace
    assert "latitude" not in trace
    assert FREE_TEXT not in caplog.text


async def test_tc094b_free_text_in_an_enumerated_field_never_reaches_the_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-072 (TC-094): an enumerated field is kept only as one of its agreed values — free text
    put in ``outcome`` never reaches the trace, while the event's name and numeric fields do."""
    log = RecordingConversationLog()
    stages = await _stages(monkeypatch, _recorder(log))

    async def drive(worker: PipelineWorker) -> None:
        await _send_metrics(
            worker,
            "metrics-1",
            [
                {
                    "type": "attempt",
                    "outcome": FREE_TEXT,
                    "network": "wifi",
                    "duration_ms": 900,
                    "t": 10,
                }
            ],
        )

    await _run_call(stages, drive)

    on_trace = _events_on_trace(log)
    assert len(on_trace) == 1, on_trace
    assert on_trace[0]["type"] == "attempt"
    assert on_trace[0]["duration_ms"] == 900
    assert on_trace[0]["t"] == 10
    assert FREE_TEXT not in json.dumps(log.records, default=str)


# --- FR-073 --------------------------------------------------------------------------------------


async def test_tc095_a_message_of_more_than_50_events_is_dropped_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-073 (TC-095): on one ready call, 51 events → nothing reaches the trace; on another, 50
    events → all 50 reach it."""
    over_log = RecordingConversationLog()
    over_stages = await _stages(monkeypatch, _recorder(over_log))

    async def drive_over(worker: PipelineWorker) -> None:
        await _send_metrics(worker, "metrics-51", [_attempt(t) for t in range(51)])

    await _run_call(over_stages, drive_over)

    at_cap_log = RecordingConversationLog()
    at_cap_stages = await _stages(monkeypatch, _recorder(at_cap_log))

    async def drive_at_cap(worker: PipelineWorker) -> None:
        await _send_metrics(worker, "metrics-50", [_attempt(t) for t in range(50)])

    await _run_call(at_cap_stages, drive_at_cap)

    assert [event["t"] for event in _events_on_trace(at_cap_log)] == list(range(50)), (
        "a message of exactly 50 events must reach the trace whole"
    )
    assert _events_on_trace(over_log) == [], "a message of 51 events must not reach the trace"
    assert _metrics_steps(over_log) == []


# --- FR-074 --------------------------------------------------------------------------------------


async def test_tc096_a_calls_metrics_are_kept_at_most_once_a_second(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-074 (TC-096): with a fake clock, messages at 0 s, 0.5 s and 1.5 s → the first and third
    reach the trace, the second is dropped."""
    now = [50.0]
    log = RecordingConversationLog()
    stages = dataclasses.replace(
        await _stages(monkeypatch, _recorder(log)), metrics_clock=lambda: now[0]
    )

    async def drive(worker: PipelineWorker) -> None:
        await _send_metrics(worker, "metrics-1", [_attempt(100)])
        now[0] = 50.5
        await _send_metrics(worker, "metrics-2", [_attempt(600)])
        now[0] = 51.5
        await _send_metrics(worker, "metrics-3", [_attempt(1600)])

    await _run_call(stages, drive)

    assert [event["t"] for event in _events_on_trace(log)] == [100, 1600]
    assert len(_metrics_steps(log)) == 2
