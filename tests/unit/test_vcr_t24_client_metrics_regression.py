"""An unknown client message never ends a call (voice-connection-resilience T-24, regression guard).

FR-040 already holds: Pipecat's ``RTVIProcessor`` turns any ``client-message`` into an
``RTVIClientMessageFrame`` and every stage of ours passes a type it does not route on. This guard
keeps it that way once ``client_metrics`` handling joins the pipeline.

Driven through the real assembly: ``realtime_stages`` + ``build_pipeline`` in a ``PipelineWorker``
(which prepends Pipecat's own ``RTVIProcessor``), the message arriving as the raw RTVI envelope the
data channel delivers. The vendor's websocket is stubbed; nothing reaches the network.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

import pytest
from loguru import logger as loguru_logger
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


async def test_tc051_an_unknown_client_message_is_ignored_and_the_call_stays_live(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """FR-040 (TC-051): a client message of type ``nonsense`` reaches the pipeline, the call stays
    live — a later press is still handled and the peer is never dropped — and nothing is logged
    as an error, by either logging framework."""
    caplog.set_level(logging.DEBUG)
    vendor_errors: list[str] = []
    sink = loguru_logger.add(lambda message: vendor_errors.append(str(message)), level="ERROR")
    log = RecordingConversationLog()
    stages = await _stages(monkeypatch, _recorder(log))
    received: list[str] = []
    finished_after_nonsense: list[bool] = []

    async def drive(worker: PipelineWorker) -> None:
        @worker.rtvi.event_handler("on_client_message")
        async def _seen(_rtvi: Any, message: Any) -> None:
            received.append(message.type)

        await _client_message(worker, "nonsense-1", "nonsense", {"anything": 1})
        await asyncio.sleep(0.15)
        finished_after_nonsense.append(worker.has_finished())
        stages.transport._client._webrtc_connection.disconnect.assert_not_awaited()  # noqa: SLF001
        await _client_message(worker, "press-1", "push_to_talk_start", None)
        await asyncio.sleep(0.15)

    try:
        await _run_call(stages, drive)
    finally:
        loguru_logger.remove(sink)

    assert received[:1] == ["nonsense"], "the unknown message never reached the pipeline"
    assert finished_after_nonsense == [False], "the call ended on an unknown client message"
    assert [record["event"] for record in log.records if record.get("event") == "press"] == [
        "press"
    ], "a press after the unknown message was not handled: the call did not stay live"
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
    assert vendor_errors == []
