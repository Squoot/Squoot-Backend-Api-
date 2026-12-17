"""Realtime-layer audit (2026-10-14), R1-R9: what the vendor connection does with a replacement's
conversation, a failed or drifted response, an event it cannot read, a release or a new press
during a replacement, unreadable function-call arguments, the session's instructions, a rotation
while a gate waits for its answer, and a transcript that is only the transcription prompt.

Asserted on the vendor wire (``send_client_event``) of the real assembled pipeline
(``realtime_stages`` + ``build_pipeline``), with the vendor's websocket standing in at the one
place the service opens it — the harness of ``test_vcr_t19_resample_24k.py``, copied.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import math
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np
import pytest
from pipecat.frames.frames import (
    EndFrame,
    InputAudioRawFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame
from pipecat.services.openai.realtime import events as realtime_events
from pipecat.workers.runner import WorkerRunner

from concierge.transport.bridge import BrainBridge
from concierge.transport.pipeline import build_pipeline
from concierge.transport.realtime import CallerAudio, caller_audio
from tests.unit._helpers import binding_for_tests

_CALLER_RATE = 16_000
_FRAME_SECONDS = 0.02
_PROMPT = (
    "An English-speaking caller is talking to Scoot, a voice assistant that finds and schedules "
    "barber, hair and beauty appointments. Expect salon and staff names, services, days, dates "
    "and times."
)
_USAGE = {
    "total_tokens": 2,
    "input_tokens": 1,
    "output_tokens": 1,
    "input_token_details": {},
    "output_token_details": {},
}

# --- Fakes (copied from test_vcr_t19_resample_24k.py, not imported) ------------------------------


class _FakeVendorSocket:
    """One vendor websocket: the receive loop iterates server events until the socket closes."""

    def __init__(self) -> None:
        self._inbox: asyncio.Queue[str | BaseException | None] = asyncio.Queue()
        self.closed = False

    async def send(self, _data: str) -> None:
        return None

    async def close(self) -> None:
        self.closed = True
        self._inbox.put_nowait(None)

    def __aiter__(self) -> _FakeVendorSocket:
        return self

    async def __anext__(self) -> str:
        message = await self._inbox.get()
        if message is None:
            raise StopAsyncIteration
        if isinstance(message, BaseException):
            raise message
        return message

    def emit(self, event: dict[str, Any]) -> None:
        self._inbox.put_nowait(json.dumps(event))

    def hang_up(self) -> None:
        """The vendor closes the connection (as it does at its session limit)."""
        self._inbox.put_nowait(None)

    def break_connection(self) -> None:
        """The connection fails under the receive loop."""
        self._inbox.put_nowait(ConnectionResetError("connection reset by peer"))


class _FakeVendor:
    """Each connect opens a new socket that announces and confirms its session, like OpenAI does
    in answer to the service's own ``session.update``."""

    def __init__(self, *, connect_delay: float = 0.0) -> None:
        self.sockets: list[_FakeVendorSocket] = []
        self.connect_delay = connect_delay

    async def connect(self, *_args: Any, **_kwargs: Any) -> _FakeVendorSocket:
        if self.connect_delay:
            await asyncio.sleep(self.connect_delay)
        socket = _FakeVendorSocket()
        number = len(self.sockets) + 1
        session: dict[str, Any] = {"type": "realtime"}
        socket.emit({"type": "session.created", "event_id": f"c{number}", "session": session})
        socket.emit({"type": "session.updated", "event_id": f"u{number}", "session": session})
        self.sockets.append(socket)
        return socket


class _FakeProbeConnection:
    async def __aenter__(self) -> _FakeProbeConnection:
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        return None

    async def close(self) -> None:
        return None


class _UnreachableContextSession:
    """An ``aiohttp`` session whose context fetch fails: the call seeds without a preload."""

    def get(self, *_args: Any, **_kwargs: Any) -> Any:
        import aiohttp

        raise aiohttp.ClientConnectionError("context endpoint unreachable")


class _Harness:
    def __init__(self) -> None:
        self.stages: Any = None
        self.worker: Any = None
        self.llm: Any = None
        self.sent: list[Any] = []
        self.errors: list[Any] = []
        self.upstream: list[Any] = []


async def _realtime_worker_with_vendor(
    monkeypatch: pytest.MonkeyPatch,
    vendor: _FakeVendor,
    *,
    on_send: Callable[[Any], Awaitable[None]] | None = None,
    **overrides: Any,
) -> _Harness:
    """Real ``realtime_stages`` and ``build_pipeline``, the vendor's real connect/receive loop
    against ``vendor``, every outbound vendor event recorded (then shown to ``on_send``), every
    ``ErrorFrame`` the service pushed (what would reach the client), and every transcription frame
    it pushed upstream."""
    from unittest.mock import AsyncMock, MagicMock

    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    from concierge.transport.pipeline import realtime_stages

    monkeypatch.setattr(
        "websockets.asyncio.client.connect", lambda *_a, **_k: _FakeProbeConnection()
    )
    monkeypatch.setattr("pipecat.services.openai.realtime.llm.websocket_connect", vendor.connect)
    kwargs: dict[str, Any] = {
        "session_id": "s1",
        "credential": binding_for_tests("tok"),
        "realtime_api_key": "rt-key",
        "realtime_base_url": "",
        "realtime_model": "gpt-realtime-2.1",
        "bridge": BrainBridge("http://brain.test", client=AsyncMock()),
        "webrtc_connection": MagicMock(spec=SmallWebRTCConnection),
    }
    kwargs.update(overrides)
    harness = _Harness()
    harness.stages = await realtime_stages(**kwargs)
    llm = harness.llm = harness.stages.realtime_llm
    llm._reconnect_backoff = (0.0, 0.0, 0.0)  # noqa: SLF001 - no real waits in tests

    async def _record_send_client_event(event: Any) -> None:
        harness.sent.append(event)
        if on_send is not None:
            await on_send(event)

    llm.send_client_event = _record_send_client_event  # type: ignore[method-assign]

    original_push_error_frame = llm.push_error_frame

    async def _recording_push_error_frame(error: Any) -> None:
        harness.errors.append(error)
        await original_push_error_frame(error)

    llm.push_error_frame = _recording_push_error_frame  # type: ignore[method-assign]

    original_push_frame = llm.push_frame

    async def _recording_push_frame(frame: Any, direction: Any = FrameDirection.DOWNSTREAM) -> None:
        if isinstance(frame, TranscriptionFrame):
            harness.upstream.append(frame)
        await original_push_frame(frame, direction)

    llm.push_frame = _recording_push_frame  # type: ignore[method-assign]

    harness.worker = PipelineWorker(
        build_pipeline(harness.stages), cancel_on_idle_timeout=False, params=PipelineParams()
    )
    return harness


def _pushed_to_talk(message_type: str, msg_id: str) -> RTVIClientMessageFrame:
    return RTVIClientMessageFrame(msg_id=msg_id, type=message_type, data=None)


def _indices(sent_events: list[Any], event_type: type) -> list[int]:
    return [i for i, e in enumerate(sent_events) if isinstance(e, event_type)]


def _count(sent_events: list[Any], event_type: type) -> int:
    return len(_indices(sent_events, event_type))


def _audio_payloads(sent_events: list[Any]) -> list[tuple[int, bytes]]:
    return [
        (i, base64.b64decode(event.audio))
        for i, event in enumerate(sent_events)
        if isinstance(event, realtime_events.InputAudioBufferAppendEvent)
    ]


def _item_texts(sent_events: list[Any], after: int) -> list[str]:
    """The text of every conversation item sent after index ``after``."""
    texts: list[str] = []
    for event in sent_events[after + 1 :]:
        if isinstance(event, realtime_events.ConversationItemCreateEvent):
            for part in event.item.content or ():
                if part.text:
                    texts.append(part.text)
    return texts


async def _wait_for(condition: Any, *, deadline_seconds: float = 5.0) -> None:
    async with asyncio.timeout(deadline_seconds):
        while not condition():  # noqa: ASYNC110 - polling test state, no event exists
            await asyncio.sleep(0.01)


async def _run(worker: Any, drive: Any) -> None:
    """Run the pipeline while ``drive`` scripts it; a failed drive cancels the runner."""
    runner = WorkerRunner()
    await runner.add_workers(worker)
    run_task = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(drive(), timeout=20.0)
        await asyncio.wait_for(asyncio.shield(run_task), timeout=15.0)
    finally:
        if not run_task.done():
            await runner.cancel()
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(run_task, timeout=5.0)


def _tone(seconds: float, *, hz: float = 440.0) -> bytes:
    """A tone at the caller's 16 kHz, 16-bit mono."""
    n = np.arange(round(seconds * _CALLER_RATE))
    return (8_000 * np.sin(2 * math.pi * hz * n / _CALLER_RATE)).astype("<i2").tobytes()


def _session_input_rate(sent_events: list[Any]) -> int:
    (first, *_rest) = _indices(sent_events, realtime_events.SessionUpdateEvent)
    audio = sent_events[first].session.audio
    fmt = audio.input.format if audio is not None and audio.input is not None else None
    rate = getattr(fmt, "rate", None) if fmt is not None else None
    return int(rate if rate is not None else realtime_events.PCMAudioFormat().rate)


def _seconds_at(audio: bytes, rate: int) -> float:
    return len(audio) / 2 / rate


def _dominant_hz(audio: bytes, rate: int) -> float:
    samples = np.frombuffer(audio[: len(audio) // 2 * 2], dtype="<i2").astype(np.float64)
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    spectrum[0] = 0.0
    return float(np.argmax(spectrum)) * rate / len(samples)


async def _speak(stages: Any, audio: bytes) -> None:
    """Microphone frames out of the input transport, in 20 ms frames at 16 kHz."""
    step = round(_FRAME_SECONDS * _CALLER_RATE) * 2
    for offset in range(0, len(audio), step):
        await stages.transport.input().push_frame(
            InputAudioRawFrame(
                audio[offset : offset + step], sample_rate=_CALLER_RATE, num_channels=1
            )
        )
    await asyncio.sleep(0.05)


async def _press_and_release(h: _Harness, audio: bytes) -> None:
    commits = _count(h.sent, realtime_events.InputAudioBufferCommitEvent)
    await h.worker.queue_frame(
        _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
    )
    await asyncio.sleep(0.05)
    await _speak(h.stages, audio)
    await h.worker.queue_frame(
        _pushed_to_talk("push_to_talk_stop", "m2"), FrameDirection.DOWNSTREAM
    )
    await _wait_for(lambda: _count(h.sent, realtime_events.InputAudioBufferCommitEvent) > commits)


async def _session_up(h: _Harness, sessions: int = 1) -> None:
    await _wait_for(lambda: _count(h.sent, realtime_events.SessionUpdateEvent) >= sessions)


def _response_done(
    *,
    status: str = "completed",
    status_details: Any = None,
    output: list[dict[str, Any]] | None = None,
    usage: dict[str, Any] | None = _USAGE,
    response_id: str = "r1",
) -> dict[str, Any]:
    response: dict[str, Any] = {
        "id": response_id,
        "object": "realtime.response",
        "status": status,
        "status_details": status_details,
        "output": output or [],
    }
    if usage is not None:
        response["usage"] = usage
    return {"type": "response.done", "event_id": f"d-{response_id}", "response": response}


def _spoken_message(item_id: str, transcript: str) -> dict[str, Any]:
    return {
        "id": item_id,
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_audio", "transcript": transcript}],
    }


def _transcribed(item_id: str, transcript: str) -> dict[str, Any]:
    return {
        "type": "conversation.item.input_audio_transcription.completed",
        "event_id": f"t-{item_id}",
        "item_id": item_id,
        "content_index": 0,
        "transcript": transcript,
    }


def _gate_tracker(h: _Harness) -> Any:
    return h.stages.gate_answer_transcript_capture._tracker  # noqa: SLF001


# --- R3: an event the service cannot read is skipped, not fatal -----------------------------------


async def test_r3_unknown_or_drifted_vendor_events_keep_the_vendor_session(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The vendor adds event types, and changes shapes, without notice. The stock receive loop
    parses every message outside any try, so one it cannot read ended the vendor session: the
    caller's press and the conversation went with it. Each such event is skipped, logged by type
    only (the parse error quotes the raw message, words included), and the session goes on."""
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(monkeypatch, vendor)

    async def _drive() -> None:
        await _session_up(h)
        socket = vendor.sockets[0]
        socket.emit(
            {
                "type": "conversation.item.input_audio_transcription.segment",
                "event_id": "x1",
                "item_id": "i1",
                "text": "my private words",
            }
        )
        socket.emit({"type": "output_audio_buffer.started", "event_id": "x2", "response_id": "r0"})
        socket.emit({"type": "input_audio_buffer.timeout_triggered", "event_id": "x3"})
        socket.emit({"type": "response.created", "event_id": "x4"})  # drifted: no response
        socket.emit({"no_type": True})
        await asyncio.sleep(0.1)
        await _press_and_release(h, _tone(0.5))
        await asyncio.sleep(0.05)
        await h.worker.queue_frame(EndFrame())

    with caplog.at_level(logging.DEBUG):
        await _run(h.worker, _drive)

    assert len(vendor.sockets) == 1, "an unreadable vendor event must not replace the session"
    assert _count(h.sent, realtime_events.SessionUpdateEvent) == 1
    assert h.errors == []
    assert "my private words" not in caplog.text, "an unreadable event's words must not be logged"


async def test_r3_a_response_done_with_drifted_usage_still_ends_the_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``usage`` without its token details fails the stock model; the response's end must still be
    seen (it releases everything that waits on it), and the session kept."""
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(monkeypatch, vendor)

    async def _drive() -> None:
        await _session_up(h)
        await _press_and_release(h, _tone(0.5))
        assert h.llm.responding
        vendor.sockets[0].emit(
            _response_done(usage={"total_tokens": 1, "input_tokens": 1, "output_tokens": 0})
        )
        await _wait_for(lambda: not h.llm.responding)
        await asyncio.sleep(0.05)
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)

    assert len(vendor.sockets) == 1, "a drifted usage block must not replace the session"
    assert h.errors == []


async def test_r3_a_failed_connection_still_replaces_the_vendor_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins the boundary: only unreadable events are skipped. A socket that fails under the loop
    still ends the vendor session, which is replaced."""
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(monkeypatch, vendor)

    async def _drive() -> None:
        await _session_up(h)
        vendor.sockets[0].break_connection()
        await _session_up(h, 2)
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)

    assert len(vendor.sockets) == 2


def _drifted_response_done(status: str, response_id: str = "r1") -> dict[str, Any]:
    """A ``response.done`` the stock model refuses even without its usage block: ``output`` is
    no longer a list."""
    done = _response_done(status=status, usage=None, response_id=response_id)
    done["response"]["output"] = {"items": [_spoken_message("m1", "my private words")]}
    return done


async def test_r3_an_unreadable_response_done_still_ends_the_response(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Skipped, it left the response pending for good: every function result waited on its end,
    rotation never found a quiet moment, and the caller's next turn was never asked for. Its end
    is seen with nothing of what it said; the session is kept."""
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(monkeypatch, vendor)
    responding_after = True

    async def _drive() -> None:
        nonlocal responding_after
        await _session_up(h)
        await _press_and_release(h, _tone(0.5))
        assert h.llm.responding
        vendor.sockets[0].emit(_drifted_response_done("completed"))
        await asyncio.sleep(0.1)
        responding_after = h.llm.responding
        await _press_and_release(h, _tone(0.5))
        await _wait_for(
            lambda: _count(h.sent, realtime_events.ResponseCreateEvent) == 2, deadline_seconds=2.0
        )
        await h.worker.queue_frame(EndFrame())

    with caplog.at_level(logging.DEBUG):
        await _run(h.worker, _drive)

    assert not responding_after, "the response's end must be seen"
    assert len(vendor.sockets) == 1
    assert h.errors == []
    assert "my private words" not in caplog.text


async def test_r3_an_unreadable_failed_response_done_is_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(monkeypatch, vendor)

    async def _drive() -> None:
        await _session_up(h)
        await _press_and_release(h, _tone(0.5))
        vendor.sockets[0].emit(_drifted_response_done("failed"))
        await _wait_for(
            lambda: _count(h.sent, realtime_events.ResponseCreateEvent) == 2, deadline_seconds=2.0
        )
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)

    assert len(vendor.sockets) == 1
    assert h.errors == []


async def test_r3_an_unreadable_error_event_still_replaces_the_vendor_session(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Whether an error the service cannot read was fatal cannot be told, so it ends the vendor
    session as the stock loop did; the session is replaced. Logged by type only."""
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(monkeypatch, vendor)

    async def _drive() -> None:
        await _session_up(h)
        vendor.sockets[0].emit(
            {"type": "error", "event_id": "e1", "error": {"message": "my private words"}}
        )
        await _session_up(h, 2)
        await h.worker.queue_frame(EndFrame())

    with caplog.at_level(logging.DEBUG):
        await _run(h.worker, _drive)

    assert len(vendor.sockets) == 2
    assert "my private words" not in caplog.text


# --- R2: a failed response, or one without usage, is not a crash ---------------------------------


async def test_r2_a_failed_response_without_details_is_retried_once_on_the_same_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``failed`` response with no usage and no error details crashed the stock handler, which
    ended the vendor session. The caller's turn is kept and asked for once more; a second failure
    is given up on. Nothing reaches the client as an error."""
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(monkeypatch, vendor)
    creates_after_retry = 0

    async def _drive() -> None:
        nonlocal creates_after_retry
        await _session_up(h)
        await _press_and_release(h, _tone(0.5))
        assert _count(h.sent, realtime_events.ResponseCreateEvent) == 1
        socket = vendor.sockets[0]
        socket.emit(_response_done(status="failed", status_details={"type": "failed"}, usage=None))
        await _wait_for(
            lambda: _count(h.sent, realtime_events.ResponseCreateEvent) == 2, deadline_seconds=2.0
        )
        socket.emit(
            _response_done(status="failed", status_details=None, usage=None, response_id="r2")
        )
        await asyncio.sleep(0.2)
        creates_after_retry = _count(h.sent, realtime_events.ResponseCreateEvent)
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)

    assert creates_after_retry == 2, "a failed retry is not retried again"
    assert len(vendor.sockets) == 1, "a failed response must not replace the vendor session"
    assert h.errors == []


async def test_r2_a_failed_response_with_an_error_is_retried_and_not_sent_to_the_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stock handler turned a failed response's error into an ``ErrorFrame`` (an RTVI error
    on the client) and dropped the turn."""
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(monkeypatch, vendor)

    async def _drive() -> None:
        await _session_up(h)
        await _press_and_release(h, _tone(0.5))
        vendor.sockets[0].emit(
            _response_done(
                status="failed",
                status_details={
                    "type": "failed",
                    "error": {"type": "server_error", "code": "server_error", "message": "boom"},
                },
            )
        )
        await _wait_for(
            lambda: _count(h.sent, realtime_events.ResponseCreateEvent) == 2, deadline_seconds=2.0
        )
        await asyncio.sleep(0.05)
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)

    assert h.errors == [], "a failed response is not the client's concern"
    assert len(vendor.sockets) == 1


async def test_r2_a_completed_response_without_usage_keeps_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(monkeypatch, vendor)

    async def _drive() -> None:
        await _session_up(h)
        await _press_and_release(h, _tone(0.5))
        vendor.sockets[0].emit(_response_done(usage=None))
        await _wait_for(lambda: not h.llm.responding)
        await asyncio.sleep(0.1)
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)

    assert len(vendor.sockets) == 1, "a response without usage must not replace the session"
    assert _count(h.sent, realtime_events.ResponseCreateEvent) == 1, "a completed one is not redone"
    assert h.errors == []


async def test_r2_a_failed_response_that_set_a_function_call_running_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Asked for again, the response can make the same call again: a second delegation running
    beside the first. The running call's result asks for the next response instead."""
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(monkeypatch, vendor)
    finish = asyncio.Event()
    started: list[str] = []
    creates_while_running = 0
    call = {
        "id": "fc1",
        "type": "function_call",
        "call_id": "call_1",
        "name": "check_opening_hours",
        "arguments": "",
    }

    async def _check_opening_hours(params: Any) -> None:
        started.append(params.tool_call_id)
        await finish.wait()
        await params.result_callback({"open": True})

    h.llm.register_function("check_opening_hours", _check_opening_hours)

    async def _drive() -> None:
        nonlocal creates_while_running
        await _session_up(h)
        await _press_and_release(h, _tone(0.5))
        socket = vendor.sockets[0]
        socket.emit({"type": "conversation.item.added", "event_id": "a1", "item": call})
        socket.emit(
            {
                "type": "response.function_call_arguments.done",
                "event_id": "a2",
                "response_id": "r1",
                "item_id": "fc1",
                "output_index": 0,
                "call_id": "call_1",
                "arguments": '{"salon": "Fade Bros"}',
            }
        )
        await _wait_for(lambda: started == ["call_1"], deadline_seconds=2.0)
        socket.emit(_response_done(status="failed", status_details=None, usage=None, output=[call]))
        await asyncio.sleep(0.2)
        creates_while_running = _count(h.sent, realtime_events.ResponseCreateEvent)
        finish.set()
        await _wait_for(
            lambda: _count(h.sent, realtime_events.ResponseCreateEvent) == 2, deadline_seconds=2.0
        )
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)

    assert creates_while_running == 1, "not asked for again while its call runs"
    assert started == ["call_1"]
    assert len(vendor.sockets) == 1


# --- R6: unreadable function-call arguments ------------------------------------------------------


async def test_r6_unreadable_function_call_arguments_are_answered_not_left_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stock handler logged a parse failure and left the call pending forever: nothing
    answered it, and a pending call keeps every scheduled rotation from running. The call is
    answered with an error the agent can act on, and a response is asked for."""
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(monkeypatch, vendor)
    call = {
        "id": "fc1",
        "type": "function_call",
        "call_id": "call_bad",
        "name": "ask_the_concierge",
        "arguments": "",
    }

    def _outputs() -> list[int]:
        return [
            i
            for i in _indices(h.sent, realtime_events.ConversationItemCreateEvent)
            if h.sent[i].item.type == "function_call_output"
            and h.sent[i].item.call_id == "call_bad"
        ]

    async def _drive() -> None:
        await _session_up(h)
        await _press_and_release(h, _tone(0.5))
        socket = vendor.sockets[0]
        socket.emit({"type": "conversation.item.added", "event_id": "a1", "item": call})
        socket.emit(
            {
                "type": "response.function_call_arguments.done",
                "event_id": "a2",
                "response_id": "r1",
                "item_id": "fc1",
                "output_index": 0,
                "call_id": "call_bad",
                "arguments": '{"request": "find a barb',
            }
        )
        socket.emit(_response_done(output=[call]))
        await _wait_for(lambda: _outputs(), deadline_seconds=2.0)
        await _wait_for(
            lambda: any(
                i > _outputs()[0] for i in _indices(h.sent, realtime_events.ResponseCreateEvent)
            ),
            deadline_seconds=2.0,
        )
        await asyncio.sleep(0.05)
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)

    assert h.llm._pending_function_calls == {}, "the call must not stay pending"  # noqa: SLF001
    (output,) = _outputs()
    assert "error" in json.loads(h.sent[output].item.output)
    assert len(vendor.sockets) == 1


async def test_r6_unreadable_arguments_ask_for_at_most_two_responses_per_caller_turn(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A model that keeps sending unreadable arguments got an error and a new response each time,
    as fast as it replied. Twice per caller turn; after that each call is still answered, but no
    response is asked for until the caller's next turn. Logged once."""
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(monkeypatch, vendor)
    creates: list[int] = []

    def _creates() -> int:
        return _count(h.sent, realtime_events.ResponseCreateEvent)

    async def _unreadable_call(n: int) -> None:
        call = {
            "id": f"fc{n}",
            "type": "function_call",
            "call_id": f"call_{n}",
            "name": "ask_the_concierge",
            "arguments": "",
        }
        socket = vendor.sockets[0]
        socket.emit({"type": "conversation.item.added", "event_id": f"a{n}", "item": call})
        socket.emit(
            {
                "type": "response.function_call_arguments.done",
                "event_id": f"b{n}",
                "response_id": f"r{n}",
                "item_id": f"fc{n}",
                "output_index": 0,
                "call_id": f"call_{n}",
                "arguments": "{",
            }
        )
        socket.emit(_response_done(output=[call], response_id=f"r{n}"))
        await asyncio.sleep(0.15)
        creates.append(_creates())

    async def _drive() -> None:
        await _session_up(h)
        await _press_and_release(h, _tone(0.5))
        creates.append(_creates())
        for n in (1, 2, 3, 4):
            await _unreadable_call(n)
        await _press_and_release(h, _tone(0.5))
        await asyncio.sleep(0.05)
        creates.append(_creates())
        await _unreadable_call(5)
        await h.worker.queue_frame(EndFrame())

    with caplog.at_level(logging.DEBUG):
        await _run(h.worker, _drive)

    assert creates == [1, 2, 3, 3, 3, 4, 5], "two per caller turn, then none until the next"
    assert h.llm._pending_function_calls == {}, "every call is still answered"  # noqa: SLF001
    outputs = [
        i
        for i in _indices(h.sent, realtime_events.ConversationItemCreateEvent)
        if h.sent[i].item.type == "function_call_output"
    ]
    assert len(outputs) == 5
    assert caplog.text.count("no response asked for until the caller's next turn") == 1


# --- R4: a release during a replacement is committed ---------------------------------------------


async def test_r4_a_release_that_lands_while_the_replacement_catches_up_is_committed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A committed release reaches the service as ``UserStoppedSpeakingFrame`` (which asks for the
    commit) and only then the client's stop message (which ended the hold). A replacement that
    caught up between the two still saw the caller holding: it handed the replay to the live path
    and committed nothing, and the stop message then committed nothing either."""
    vendor = _FakeVendor(connect_delay=0.2)
    h = await _realtime_worker_with_vendor(monkeypatch, vendor)
    llm = h.llm
    real_process_frame = llm.process_frame

    async def _stop_after_catch_up(frame: Any, direction: FrameDirection) -> None:
        if isinstance(frame, RTVIClientMessageFrame) and frame.type == "push_to_talk_stop":
            await _wait_for(lambda: not llm._replacing)  # noqa: SLF001
        await real_process_frame(frame, direction)

    llm.process_frame = _stop_after_catch_up  # type: ignore[method-assign]

    async def _drive() -> None:
        await _session_up(h)
        await h.worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await _speak(h.stages, _tone(0.5))
        vendor.sockets[0].hang_up()
        await asyncio.sleep(0.05)  # the replacement is still connecting
        await h.worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m2"), FrameDirection.DOWNSTREAM
        )
        await _wait_for(
            lambda: _count(h.sent, realtime_events.InputAudioBufferCommitEvent),
            deadline_seconds=2.0,
        )
        await asyncio.sleep(0.05)
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)

    updates = _indices(h.sent, realtime_events.SessionUpdateEvent)
    assert len(updates) == 2
    (commit,) = _indices(h.sent, realtime_events.InputAudioBufferCommitEvent)
    assert commit > updates[1], "the release must be committed on the new session"


# --- R5: a new press during the replay gets only its own audio -----------------------------------


async def _press_during_replay(
    monkeypatch: pytest.MonkeyPatch, *, old_seconds: float, gate_started_speaking: bool
) -> tuple[_Harness, int]:
    """The old hold is released while its vendor session is being replaced; at the replay's first
    append to the new session the caller presses again and holds 0.5 s of 880 Hz, then releases.
    With ``gate_started_speaking`` the press's interruption reaches the service but its
    ``UserStartedSpeakingFrame`` waits until the replay is over."""
    vendor = _FakeVendor(connect_delay=0.2)
    h = _Harness()
    fired = False

    async def _on_send(event: Any) -> None:
        nonlocal fired
        if fired or not isinstance(event, realtime_events.InputAudioBufferAppendEvent):
            return
        if _count(h.sent, realtime_events.SessionUpdateEvent) < 2:
            return
        fired = True
        clears = _count(h.sent, realtime_events.InputAudioBufferClearEvent)
        await h.worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m3"), FrameDirection.DOWNSTREAM
        )
        if gate_started_speaking:
            await _wait_for(
                lambda: _count(h.sent, realtime_events.InputAudioBufferClearEvent) > clears
            )
            return
        await _wait_for(lambda: h.llm._holding)  # noqa: SLF001
        await _speak(h.stages, _tone(0.5, hz=880.0))
        await _wait_for(lambda: len(h.llm._hold_audio) >= 16_000)  # noqa: SLF001

    built = await _realtime_worker_with_vendor(monkeypatch, vendor, on_send=_on_send)
    h.__dict__.update(built.__dict__)
    llm = h.llm
    if gate_started_speaking:
        real_process_frame = llm.process_frame

        async def _late_started_speaking(frame: Any, direction: FrameDirection) -> None:
            if isinstance(frame, UserStartedSpeakingFrame) and fired:
                await _wait_for(lambda: not llm._replacing)  # noqa: SLF001
            await real_process_frame(frame, direction)

        llm.process_frame = _late_started_speaking  # type: ignore[method-assign]

    async def _drive() -> None:
        await _session_up(h)
        await h.worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await _speak(h.stages, _tone(old_seconds))
        vendor.sockets[0].hang_up()
        await asyncio.sleep(0.05)
        await h.worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m2"), FrameDirection.DOWNSTREAM
        )
        await _wait_for(lambda: fired)
        await _wait_for(lambda: not llm._replacing)  # noqa: SLF001
        if gate_started_speaking:
            await _wait_for(lambda: llm._holding)  # noqa: SLF001
            await _speak(h.stages, _tone(0.5, hz=880.0))
        await asyncio.sleep(0.05)
        commits = _count(h.sent, realtime_events.InputAudioBufferCommitEvent)
        await h.worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m4"), FrameDirection.DOWNSTREAM
        )
        await _wait_for(
            lambda: _count(h.sent, realtime_events.InputAudioBufferCommitEvent) > commits,
            deadline_seconds=3.0,
        )
        await asyncio.sleep(0.1)
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)
    return h, _session_input_rate(h.sent)


def _assert_the_new_turn_is_only_the_new_press(h: _Harness, rate: int) -> None:
    updates = _indices(h.sent, realtime_events.SessionUpdateEvent)
    assert len(updates) == 2
    commits = _indices(h.sent, realtime_events.InputAudioBufferCommitEvent)
    assert len(commits) == 1, "the old hold was overtaken by the press: one turn, the new one"
    (commit,) = commits
    last_clear = max(
        i for i in _indices(h.sent, realtime_events.InputAudioBufferClearEvent) if i < commit
    )
    assert last_clear > updates[1]
    turn = b"".join(a for i, a in _audio_payloads(h.sent) if last_clear < i < commit)
    assert _seconds_at(turn, rate) == pytest.approx(0.5, abs=0.05), (
        "the committed turn must be the new press's 0.5 s, all of it and nothing older"
    )
    assert _dominant_hz(turn, rate) == pytest.approx(880.0, abs=10.0)


async def test_r5_a_press_during_the_replay_commits_only_its_own_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The replay kept going over the new press's buffer from the old one's offset (missing the
    new press's start), then handed the OLD stream's resampler to the live path, so the new turn
    got the old hold's filter tail and lost its own first audio."""
    h, rate = await _press_during_replay(monkeypatch, old_seconds=1.0, gate_started_speaking=False)
    _assert_the_new_turn_is_only_the_new_press(h, rate)


async def test_r5_a_press_whose_interruption_lands_mid_replay_gets_no_old_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The press's interruption clears the vendor's buffer before its ``UserStartedSpeakingFrame``
    arrives. A replay that went on in between sent the rest of the old hold after the clear, and
    committed that remnant as a turn of its own."""
    h, rate = await _press_during_replay(monkeypatch, old_seconds=3.0, gate_started_speaking=True)
    _assert_the_new_turn_is_only_the_new_press(h, rate)


# --- R7: the voice prompt is the session's instructions ------------------------------------------


async def test_r7_every_session_update_carries_the_voice_prompt_and_no_async_tools_addon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The prompt went in as a conversation item while the session's own instructions held only
    Pipecat's addons — one of which (async tools: "answer what the user just said first, then add
    the result") contradicts the prompt's "go quiet, then speak once with the result". The prompt
    is the session's instructions, on the first session and every replacement, and the seed sends
    no second copy."""
    from concierge.voice_preload import realtime_voice_instructions

    prompt = realtime_voice_instructions()
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(
        monkeypatch,
        vendor,
        aiohttp_session=_UnreachableContextSession(),
        context_base_url="http://brain.test",
    )

    async def _drive() -> None:
        await _session_up(h)
        await asyncio.sleep(0.05)
        vendor.sockets[0].hang_up()
        await _session_up(h, 2)
        await asyncio.sleep(0.05)
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)

    updates = _indices(h.sent, realtime_events.SessionUpdateEvent)
    assert len(updates) == 2
    for i in updates:
        instructions = h.sent[i].session.instructions or ""
        assert instructions.startswith(prompt), "the session's instructions are the voice prompt"
        assert "ASYNC TOOLS" not in instructions, "the async-tools addon contradicts the prompt"
    assert prompt not in _item_texts(h.sent, -1), "no second copy as a conversation item"


# --- R8: no rotation while a gate waits for its answer -------------------------------------------


async def test_r8_a_scheduled_rotation_waits_while_a_gate_awaits_the_callers_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A confirmation question asked and not yet answered is not a quiet moment: rotating then
    loses the question the caller is about to answer."""
    import concierge.transport.realtime as realtime_module

    monkeypatch.setattr(realtime_module, "_ROTATION_POLL_SECONDS", 0.02)
    monkeypatch.setattr(realtime_module, "_QUIET_SECONDS", 0.0)
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(monkeypatch, vendor, vendor_rotate_after_seconds=0.2)
    sockets_while_gated = 0

    async def _drive() -> None:
        nonlocal sockets_while_gated
        await _session_up(h)
        _gate_tracker(h).gate_asked({"hold_id": "hold-1", "action": "book"})
        await asyncio.sleep(0.5)  # well past due, nothing else going on
        sockets_while_gated = len(vendor.sockets)
        _gate_tracker(h).gate_asked(None)  # the gate was answered
        await _wait_for(lambda: len(vendor.sockets) >= 2, deadline_seconds=2.0)
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)

    assert sockets_while_gated == 1, "no rotation while a gate awaits the caller's answer"


async def test_r8_near_the_vendors_limit_a_rotation_no_longer_waits_for_the_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gate the caller never answers held rotation off until the vendor ended the session
    itself, mid-answer and at no quiet moment. Within the rotation margin of the vendor's limit
    the rotation runs anyway; the recap carries the open question to the new session."""
    import concierge.transport.realtime as realtime_module

    monkeypatch.setattr(realtime_module, "_ROTATION_POLL_SECONDS", 0.02)
    monkeypatch.setattr(realtime_module, "_QUIET_SECONDS", 0.0)
    monkeypatch.setattr(realtime_module, "_VENDOR_SESSION_LIMIT_SECONDS", 2.0)
    monkeypatch.setattr(realtime_module, "_EXPIRY_MARGIN_SECONDS", 1.0)
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(monkeypatch, vendor, vendor_rotate_after_seconds=0.2)
    question = "Shall I book the 10 am cut at Fade Bros on Friday?"
    sockets_while_gated = 0
    gate_open_at_rotation = False

    async def _drive() -> None:
        nonlocal sockets_while_gated, gate_open_at_rotation
        await _session_up(h)
        tracker = _gate_tracker(h)
        tracker.gate_asked({"hold_id": "hold-1", "action": "book"})
        tracker._question_text = question  # noqa: SLF001 - the gate's first ask, as handed over
        await asyncio.sleep(0.4)  # due, but the limit is still well away
        sockets_while_gated = len(vendor.sockets)
        await _wait_for(lambda: len(vendor.sockets) >= 2, deadline_seconds=3.0)
        gate_open_at_rotation = tracker.awaiting_answer
        await _session_up(h, 2)
        await asyncio.sleep(0.1)
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)

    assert sockets_while_gated == 1, "the gate still holds a due rotation off at first"
    assert gate_open_at_rotation, "rotated while the gate was still open"
    updates = _indices(h.sent, realtime_events.SessionUpdateEvent)
    assert question in " ".join(_item_texts(h.sent, updates[1])), "the recap carries the question"


# --- R9: a transcript that is only the prompt, or only punctuation, is no words ------------------


@pytest.mark.parametrize(
    ("transcript", "reason"),
    [
        (_PROMPT, "prompt_echo"),
        ("Expect salon and staff names, services, days, dates and times.", "prompt_echo"),
        ("...", "punctuation"),
        (" ? ", "punctuation"),
        ("", "empty"),
    ],
)
async def test_r9_a_prompt_echo_or_punctuation_is_not_the_callers_words(
    monkeypatch: pytest.MonkeyPatch, transcript: str, reason: str
) -> None:
    """On silence or noise the transcription model can return its own prompt, or a lone mark.
    That reached the client as what the caller said and the gate as their answer. It is treated
    as no transcript: the turn could not be transcribed, and the listener is told which of these
    it was (2026-10-15: the log could not say)."""
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(
        monkeypatch,
        vendor,
        input_transcription_model="gpt-4o-transcribe",
        input_transcription_prompt=_PROMPT,
    )
    failed: list[tuple[str, str]] = []
    h.llm.set_transcription_failed_listener(lambda item_id, why: failed.append((item_id, why)))

    async def _drive() -> None:
        await _session_up(h)
        vendor.sockets[0].emit(_transcribed("item-1", transcript))
        await asyncio.sleep(0.1)
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)

    assert h.upstream == [], "not passed on as the caller's words"
    assert failed == [("item-1", reason)], "the turn counts as one the vendor could not transcribe"


def _pcm(*parts: tuple[float, float]) -> bytes:
    """16 kHz PCM of ``(seconds, amplitude)`` parts: a 440 Hz sine at that peak, 0 for silence."""
    chunks = []
    for seconds, amplitude in parts:
        t = np.arange(int(_CALLER_RATE * seconds)) / _CALLER_RATE
        chunks.append(amplitude * np.sin(2 * np.pi * 440 * t))
    return np.concatenate(chunks).astype(np.int16).tobytes()


@pytest.mark.parametrize(
    ("audio", "expected"),
    [
        (b"", CallerAudio(audio_ms=0, level_dbfs=-100, peak_dbfs=-100, voiced_pct=0)),
        (_pcm((1.0, 0)), CallerAudio(audio_ms=1000, level_dbfs=-100, peak_dbfs=-100, voiced_pct=0)),
        # A sine's RMS is its peak / sqrt(2): 3 dB under it.
        (
            _pcm((1.0, 16384)),
            CallerAudio(audio_ms=1000, level_dbfs=-9, peak_dbfs=-6, voiced_pct=100),
        ),
        (
            _pcm((0.5, 16384), (0.5, 0)),
            CallerAudio(audio_ms=1000, level_dbfs=-12, peak_dbfs=-6, voiced_pct=50),
        ),
        # Audible to a meter, not speech: -60 dBFS, a quiet room's floor.
        (_pcm((1.0, 33)), CallerAudio(audio_ms=1000, level_dbfs=-63, peak_dbfs=-60, voiced_pct=0)),
    ],
)
def test_a_holds_audio_is_measured_in_numbers_only(audio: bytes, expected: CallerAudio) -> None:
    """2026-10-15: a turn the vendor could not transcribe could not be told apart from one too
    quiet to transcribe. The release measures its hold: level, peak, and how much of it was loud
    enough to be speech."""
    assert caller_audio(audio, _CALLER_RATE) == expected


async def test_every_committed_release_reports_its_holds_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Through the real service: the measurement is of the hold the vendor was sent."""
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(monkeypatch, vendor)
    measured: list[CallerAudio] = []
    h.llm.set_caller_audio_listener(measured.append)

    async def _drive() -> None:
        await _session_up(h)
        await _press_and_release(h, _pcm((0.5, 16384), (0.5, 0)))
        await asyncio.sleep(0.1)
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)

    assert [(m.audio_ms, m.voiced_pct) for m in measured] == [(1000, 50)]


@pytest.mark.parametrize(
    ("transcript", "shown", "reason"),
    [
        ("Squoot.", [], ["prompt_echo"]),
        ("squoot?", [], ["prompt_echo"]),
        ("Hey Squoot.", ["Hey Squoot."], []),
        ("Squoot, book me a haircut", ["Squoot, book me a haircut"], []),
    ],
)
async def test_r9_a_one_word_prompt_echoed_whole_is_not_the_callers_words(
    monkeypatch: pytest.MonkeyPatch, transcript: str, shown: list[str], reason: list[str]
) -> None:
    """The brand word is the prompt (2026-10-27: "Hey Squoot" was transcribed "He is gut."). A
    silent press echoes it as one word, under the five a partial echo needs, so the whole prompt
    is an echo at any length. A turn with the caller's own words beside it is theirs."""
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(
        monkeypatch,
        vendor,
        input_transcription_model="gpt-4o-transcribe",
        input_transcription_prompt="Squoot",
    )
    failed: list[str] = []
    h.llm.set_transcription_failed_listener(lambda _item_id, why: failed.append(why))

    async def _drive() -> None:
        await _session_up(h)
        vendor.sockets[0].emit(_transcribed("item-1", transcript))
        await asyncio.sleep(0.1)
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)

    assert [f.text for f in h.upstream] == shown
    assert failed == reason


@pytest.mark.parametrize("transcript", ["Barber.", "Yes, book it.", "Hair and beauty, please"])
async def test_r9_real_words_still_pass(monkeypatch: pytest.MonkeyPatch, transcript: str) -> None:
    """Pins the boundary: a short answer that happens to share words with the prompt is the
    caller's."""
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(
        monkeypatch,
        vendor,
        input_transcription_model="gpt-4o-transcribe",
        input_transcription_prompt=_PROMPT,
    )
    failed: list[str] = []
    h.llm.set_transcription_failed_listener(lambda item_id, _why: failed.append(item_id))

    async def _drive() -> None:
        await _session_up(h)
        vendor.sockets[0].emit(_transcribed("item-1", transcript))
        await asyncio.sleep(0.1)
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)

    assert [f.text for f in h.upstream] == [transcript]
    assert failed == []


# --- R1: a replacement session keeps the conversation --------------------------------------------


async def test_r1_a_replacement_session_is_told_the_conversation_so_far(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A replacement started from the seed alone: the caller's last turns, what the agent said, and
    the question the caller was about to answer were gone. The last turns, and an open gate's
    question, go to the new session after its seed. Never logged."""
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(
        monkeypatch,
        vendor,
        input_transcription_model="gpt-4o-transcribe",
        input_transcription_prompt=_PROMPT,
    )
    question = "Shall I book the 10 am cut at Fade Bros on Friday?"

    async def _drive() -> None:
        await _session_up(h)
        socket = vendor.sockets[0]
        await _press_and_release(h, _tone(0.5))
        socket.emit(_transcribed("item-1", "Book me a haircut on Friday morning"))
        socket.emit(_response_done(output=[_spoken_message("m1", question)]))
        await _wait_for(lambda: not h.llm.responding)
        tracker = _gate_tracker(h)
        tracker.gate_asked({"hold_id": "hold-1", "action": "book"})
        tracker._question_text = question  # noqa: SLF001 - the gate's first ask, as handed over
        await asyncio.sleep(0.05)
        socket.hang_up()
        await _session_up(h, 2)
        await asyncio.sleep(0.1)
        await h.worker.queue_frame(EndFrame())

    with caplog.at_level(logging.DEBUG):
        await _run(h.worker, _drive)

    updates = _indices(h.sent, realtime_events.SessionUpdateEvent)
    assert len(updates) == 2
    carried = " ".join(_item_texts(h.sent, updates[1]))
    assert "Book me a haircut on Friday morning" in carried, "the caller's last turn"
    assert question in carried, "what the agent said, and the question awaiting an answer"
    assert "haircut" not in caplog.text and "Fade Bros" not in caplog.text, "never logged"


def _caller_item_added(item_id: str) -> dict[str, Any]:
    return {
        "type": "conversation.item.added",
        "event_id": f"added-{item_id}",
        "item": {
            "id": item_id,
            "type": "message",
            "role": "user",
            "status": "completed",
            "content": [{"type": "input_audio", "transcript": None}],
        },
    }


@pytest.mark.parametrize("untranscribed", ["failed", "no_words"])
async def test_r1_a_caller_turn_that_could_not_be_transcribed_takes_no_recap_line(
    monkeypatch: pytest.MonkeyPatch, untranscribed: str
) -> None:
    """Its place stayed in the recap with nothing to fill it; a few such turns pushed older, real
    lines out."""
    import concierge.transport.realtime as realtime_module

    monkeypatch.setattr(realtime_module, "_RECAP_LINES", 2)
    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(
        monkeypatch,
        vendor,
        input_transcription_model="gpt-4o-transcribe",
        input_transcription_prompt=_PROMPT,
    )

    async def _drive() -> None:
        await _session_up(h)
        socket = vendor.sockets[0]
        socket.emit(_caller_item_added("item-1"))
        socket.emit(_transcribed("item-1", "Book me a haircut on Friday morning"))
        socket.emit(_response_done(output=[_spoken_message("m1", "Which salon would you like?")]))
        for item_id in ("item-2", "item-3", "item-4"):
            socket.emit(_caller_item_added(item_id))
            if untranscribed == "failed":
                socket.emit(
                    {
                        "type": "conversation.item.input_audio_transcription.failed",
                        "event_id": f"f-{item_id}",
                        "item_id": item_id,
                        "content_index": 0,
                        "error": {"type": "transcription_error", "code": "x", "message": "x"},
                    }
                )
            else:
                socket.emit(_transcribed(item_id, "..."))
        await asyncio.sleep(0.1)
        socket.hang_up()
        await _session_up(h, 2)
        await asyncio.sleep(0.1)
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)

    updates = _indices(h.sent, realtime_events.SessionUpdateEvent)
    carried = " ".join(_item_texts(h.sent, updates[1]))
    assert "Book me a haircut on Friday morning" in carried
    assert "Which salon would you like?" in carried


# --- R10: a release with no press open commits nothing -------------------------------------------


@pytest.mark.parametrize("press", ["never_pressed", "released", "tapped", "cancelled", "cut"])
async def test_r10_a_release_with_no_press_open_commits_nothing(
    monkeypatch: pytest.MonkeyPatch, press: str
) -> None:
    """A release reaching the service with no press open (a stray or repeated one, or one whose
    press a cancel, a cut or a tap too short to commit already ended) committed the vendor's empty
    buffer and asked for a response; the vendor's ``input_audio_buffer_commit_empty`` is fatal and
    replaced the session."""
    from concierge.transport.turn_signal import PressCutFrame

    vendor = _FakeVendor()
    h = await _realtime_worker_with_vendor(monkeypatch, vendor)
    before: dict[type, int] = {}
    wire = (realtime_events.InputAudioBufferCommitEvent, realtime_events.ResponseCreateEvent)

    async def _drive() -> None:
        await _session_up(h)
        if press == "released":
            await _press_and_release(h, _tone(0.5))
            await asyncio.sleep(0.2)
        elif press in ("tapped", "cancelled", "cut"):
            await h.worker.queue_frame(
                _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
            )
            await asyncio.sleep(0.05)
            await _speak(h.stages, _tone(0.1 if press == "tapped" else 0.5))
            if press == "tapped":  # too short to commit: no release frame, only the message
                await h.worker.queue_frame(
                    _pushed_to_talk("push_to_talk_stop", "m2"), FrameDirection.DOWNSTREAM
                )
            elif press == "cancelled":
                await h.worker.queue_frame(
                    _pushed_to_talk("push_to_talk_cancel", "m2"), FrameDirection.DOWNSTREAM
                )
            else:
                await h.worker.queue_frame(PressCutFrame(), FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.2)
        before.update({kind: _count(h.sent, kind) for kind in wire})
        await h.worker.queue_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.3)
        await h.worker.queue_frame(EndFrame())

    await _run(h.worker, _drive)

    assert {kind: _count(h.sent, kind) for kind in wire} == before, "nothing committed or asked for"
    assert len(vendor.sockets) == 1
