"""T-19 (`voice-connection-resilience`): caller audio reaches the realtime model at the rate its
session expects — 24 kHz — instead of the pipeline's 16 kHz bytes labelled as 24 kHz, live, on a
replay after a vendor-session replacement, and end to end between two real WebRTC peers.

Asserted on the vendor wire (``send_client_event``) of the real assembled pipeline
(``realtime_stages`` + ``build_pipeline``), with the vendor's websocket standing in at the one
place the service opens it. The rate the session expects is read from the session update the
service itself sends. A 16 kHz stream sent unconverted plays back at 1.5x on a 24 kHz session: its
duration shrinks to two thirds and a 440 Hz tone becomes 660 Hz, so each test checks both.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import fractions
import json
import math
import time
from typing import Any

import numpy as np
import pytest
from pipecat.frames.frames import EndFrame, InputAudioRawFrame
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame
from pipecat.workers.runner import WorkerRunner

from concierge.transport.bridge import BrainBridge
from concierge.transport.pipeline import build_pipeline
from tests.unit._helpers import binding_for_tests

_CALLER_RATE = 16_000
_TONE_HZ = 440.0
_FRAME_SECONDS = 0.02

# --- Fakes (copied from test_transport_pipeline.py, not imported) --------------------------------


class _FakeVendorSocket:
    """One vendor websocket: the receive loop iterates server events until the socket closes."""

    def __init__(self) -> None:
        self._inbox: asyncio.Queue[str | None] = asyncio.Queue()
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
        return message

    def emit(self, event: dict[str, Any]) -> None:
        self._inbox.put_nowait(json.dumps(event))

    def hang_up(self) -> None:
        """The vendor closes the connection (as it does at its session limit)."""
        self._inbox.put_nowait(None)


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


async def _realtime_worker_with_vendor(
    monkeypatch: pytest.MonkeyPatch, vendor: _FakeVendor, webrtc_connection: Any = None
) -> tuple[Any, Any, list[Any]]:
    """Real ``realtime_stages`` and ``build_pipeline``, the vendor's real connect/receive loop
    against ``vendor``, and every outbound vendor event recorded."""
    from unittest.mock import AsyncMock, MagicMock

    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    from concierge.transport.pipeline import realtime_stages

    monkeypatch.setattr(
        "websockets.asyncio.client.connect", lambda *_a, **_k: _FakeProbeConnection()
    )
    monkeypatch.setattr("pipecat.services.openai.realtime.llm.websocket_connect", vendor.connect)
    stages = await realtime_stages(
        session_id="s1",
        credential=binding_for_tests("tok"),
        realtime_api_key="rt-key",
        realtime_base_url="",
        realtime_model="gpt-realtime-2.1",
        bridge=BrainBridge("http://brain.test", client=AsyncMock()),
        webrtc_connection=webrtc_connection or MagicMock(spec=SmallWebRTCConnection),
    )
    llm = stages.realtime_llm
    llm._reconnect_backoff = (0.0, 0.0, 0.0)  # noqa: SLF001 - no real waits in tests

    sent_events: list[Any] = []

    async def _record_send_client_event(event: Any) -> None:
        sent_events.append(event)

    llm.send_client_event = _record_send_client_event  # type: ignore[method-assign]

    pipeline = build_pipeline(stages)
    worker = PipelineWorker(pipeline, cancel_on_idle_timeout=False, params=PipelineParams())
    return stages, worker, sent_events


def _pushed_to_talk(message_type: str, msg_id: str) -> RTVIClientMessageFrame:
    return RTVIClientMessageFrame(msg_id=msg_id, type=message_type, data=None)


def _indices(sent_events: list[Any], event_type: type) -> list[int]:
    return [i for i, e in enumerate(sent_events) if isinstance(e, event_type)]


def _audio_payloads(sent_events: list[Any]) -> list[tuple[int, bytes]]:
    from pipecat.services.openai.realtime import events as realtime_events

    return [
        (i, base64.b64decode(event.audio))
        for i, event in enumerate(sent_events)
        if isinstance(event, realtime_events.InputAudioBufferAppendEvent)
    ]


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


# --- Audio measurement ---------------------------------------------------------------------------


def _tone(seconds: float, *, start_sample: int = 0) -> bytes:
    """A 440 Hz tone at the caller's 16 kHz, 16-bit mono; ``start_sample`` keeps the phase
    continuous across consecutive segments."""
    count = round(seconds * _CALLER_RATE)
    n = np.arange(start_sample, start_sample + count)
    samples = 8_000 * np.sin(2 * math.pi * _TONE_HZ * n / _CALLER_RATE)
    return samples.astype("<i2").tobytes()


def _session_input_rate(sent_events: list[Any]) -> int:
    """The input rate the session the service configured expects. Unset means the vendor's PCM
    default, which Pipecat's own format model pins (``PCMAudioFormat.rate``)."""
    from pipecat.services.openai.realtime import events as realtime_events

    (first, *_rest) = _indices(sent_events, realtime_events.SessionUpdateEvent)
    audio = sent_events[first].session.audio
    fmt = audio.input.format if audio is not None and audio.input is not None else None
    rate = getattr(fmt, "rate", None) if fmt is not None else None
    return int(rate if rate is not None else realtime_events.PCMAudioFormat().rate)


def _seconds_at(audio: bytes, rate: int) -> float:
    return len(audio) / 2 / rate


def _dominant_hz(audio: bytes, rate: int) -> float:
    """The loudest frequency in ``audio`` when it is played at ``rate``."""
    samples = np.frombuffer(audio[: len(audio) // 2 * 2], dtype="<i2").astype(np.float64)
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    spectrum[0] = 0.0
    return float(np.argmax(spectrum)) * rate / len(samples)


async def _speak(stages: Any, audio: bytes) -> None:
    """Hand the pipeline microphone frames where WebRTC does: out of the input transport, in
    20 ms frames at the pipeline's 16 kHz."""
    step = round(_FRAME_SECONDS * _CALLER_RATE) * 2
    for offset in range(0, len(audio), step):
        await stages.transport.input().push_frame(
            InputAudioRawFrame(
                audio[offset : offset + step], sample_rate=_CALLER_RATE, num_channels=1
            )
        )
    await asyncio.sleep(0.05)


# --- TC-022 / FR-022: live caller audio ----------------------------------------------------------


async def test_tc022_live_caller_audio_reaches_the_model_at_the_session_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-022 (TC-022): one second of 16 kHz caller audio, held and released, reaches the vendor
    as one second of audio at the rate the session expects (24 kHz), its pitch unchanged."""
    from pipecat.services.openai.realtime import events as realtime_events

    vendor = _FakeVendor()
    stages, worker, sent_events = await _realtime_worker_with_vendor(monkeypatch, vendor)
    spoken = _tone(1.0)
    press_at = 0

    async def _drive() -> None:
        nonlocal press_at
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 1)
        press_at = len(sent_events)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await _speak(stages, spoken)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m2"), FrameDirection.DOWNSTREAM
        )
        await _wait_for(lambda: _indices(sent_events, realtime_events.InputAudioBufferCommitEvent))
        await asyncio.sleep(0.05)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    rate = _session_input_rate(sent_events)
    assert rate == 24_000, "the realtime session expects 24 kHz PCM"
    (commit,) = _indices(sent_events, realtime_events.InputAudioBufferCommitEvent)
    sent = b"".join(audio for i, audio in _audio_payloads(sent_events) if press_at < i < commit)
    assert sent, "the held audio must actually have reached the vendor (the live path fired)"
    assert _seconds_at(sent, rate) == pytest.approx(1.0, abs=0.05), (
        "1.0 s of caller audio must be 1.0 s at the session's rate — 16 kHz bytes sent as-is "
        "play as 0.67 s"
    )
    assert _dominant_hz(sent, rate) == pytest.approx(_TONE_HZ, abs=10.0), (
        "a 440 Hz caller tone must stay 440 Hz at the session's rate — unconverted it is 660 Hz"
    )


# --- TC-023 / FR-023: replay after a vendor-session replacement ----------------------------------


async def test_tc023_replayed_hold_reaches_the_new_session_at_the_session_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-023 (TC-023): the vendor drops mid-hold and the caller releases while its replacement
    is still opening. Everything the new session receives before the commit is the hold replayed
    from its first byte — and it must arrive at the session's 24 kHz, duration preserved."""
    from pipecat.services.openai.realtime import events as realtime_events

    vendor = _FakeVendor(connect_delay=0.2)
    stages, worker, sent_events = await _realtime_worker_with_vendor(monkeypatch, vendor)
    before = _tone(0.5)
    during = _tone(0.5, start_sample=len(before) // 2)

    async def _drive() -> None:
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 1)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await _speak(stages, before)
        vendor.sockets[0].hang_up()
        await asyncio.sleep(0.05)  # the replacement is still connecting
        await _speak(stages, during)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m2"), FrameDirection.DOWNSTREAM
        )
        await _wait_for(lambda: _indices(sent_events, realtime_events.InputAudioBufferCommitEvent))
        await asyncio.sleep(0.05)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    rate = _session_input_rate(sent_events)
    updates = _indices(sent_events, realtime_events.SessionUpdateEvent)
    assert len(updates) == 2, "the vendor session must actually have been replaced"
    (commit,) = _indices(sent_events, realtime_events.InputAudioBufferCommitEvent)
    assert commit > updates[1], "the release must be committed on the new session"
    replayed = b"".join(
        audio for i, audio in _audio_payloads(sent_events) if updates[1] < i < commit
    )
    assert replayed, "the hold must actually have been replayed to the new session"
    assert _seconds_at(replayed, rate) == pytest.approx(1.0, abs=0.05), (
        "the replayed 1.0 s hold must be 1.0 s at the session's rate — 16 kHz bytes replayed "
        "as-is play as 0.67 s"
    )
    assert _dominant_hz(replayed, rate) == pytest.approx(_TONE_HZ, abs=10.0), (
        "the replayed 440 Hz tone must stay 440 Hz at the session's rate — unconverted it is 660 Hz"
    )


# --- TC-088 / SC-002: two real WebRTC peers ------------------------------------------------------


async def test_tc088_loopback_caller_audio_reaches_the_model_at_the_session_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SC-002 (TC-088): a real aiortc caller peer streams a 440 Hz tone at 16 kHz to the voice
    service's real ``SmallWebRTCConnection`` in-process (Opus over a real loopback ICE/DTLS
    connection). What reaches the speech-model boundary during the hold is at the session's
    24 kHz: the tone is still 440 Hz and the duration matches how long the control was held."""
    import av
    from aiortc import (
        MediaStreamTrack,
        RTCConfiguration,
        RTCPeerConnection,
        RTCSessionDescription,
    )
    from pipecat.services.openai.realtime import events as realtime_events
    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    class _CallerTone(MediaStreamTrack):
        """A microphone producing a 440 Hz tone at 16 kHz, paced in real time."""

        kind = "audio"

        def __init__(self) -> None:
            super().__init__()
            self._sample = 0
            self._started: float | None = None

        async def recv(self) -> av.AudioFrame:
            samples = round(_FRAME_SECONDS * _CALLER_RATE)
            if self._started is None:
                self._started = time.monotonic()
            due = self._started + self._sample / _CALLER_RATE
            await asyncio.sleep(max(0.0, due - time.monotonic()))
            pcm = np.frombuffer(_tone(_FRAME_SECONDS, start_sample=self._sample), dtype="<i2")
            frame = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
            frame.sample_rate = _CALLER_RATE
            frame.pts = self._sample
            frame.time_base = fractions.Fraction(1, _CALLER_RATE)
            self._sample += samples
            return frame

    # No ICE servers on either peer: aiortc's default config queries a public STUN server, and
    # this test never leaves the process.
    caller = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    caller.addTrack(_CallerTone())
    offer = await caller.createOffer()
    await caller.setLocalDescription(offer)
    service_peer = SmallWebRTCConnection(ice_servers=[])
    assert service_peer.ice_servers == []
    await service_peer.initialize(sdp=caller.localDescription.sdp, type="offer")
    answer = service_peer.get_answer()
    assert answer is not None
    await caller.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type="answer"))

    vendor = _FakeVendor()
    _stages, worker, sent_events = await _realtime_worker_with_vendor(
        monkeypatch, vendor, webrtc_connection=service_peer
    )
    held_seconds = 0.0
    press_at = 0

    async def _drive() -> None:
        nonlocal held_seconds, press_at
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 1)
        await _wait_for(
            lambda: service_peer.pc.connectionState == "connected", deadline_seconds=10.0
        )
        await asyncio.sleep(0.5)  # the caller's audio is flowing through the transport
        press_at = len(sent_events)
        pressed = time.monotonic()
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(1.5)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m2"), FrameDirection.DOWNSTREAM
        )
        held_seconds = time.monotonic() - pressed
        await _wait_for(lambda: _indices(sent_events, realtime_events.InputAudioBufferCommitEvent))
        await asyncio.sleep(0.05)
        await worker.queue_frame(EndFrame())

    try:
        await _run(worker, _drive)
    finally:
        await caller.close()

    rate = _session_input_rate(sent_events)
    (commit,) = _indices(sent_events, realtime_events.InputAudioBufferCommitEvent)
    sent = b"".join(audio for i, audio in _audio_payloads(sent_events) if press_at < i < commit)
    assert _seconds_at(sent, rate) > 0.5, "the caller's audio must actually have crossed the peers"
    assert _dominant_hz(sent, rate) == pytest.approx(_TONE_HZ, abs=15.0), (
        "the caller's 440 Hz tone must be 440 Hz at the session's rate — unconverted it is 660 Hz"
    )
    assert _seconds_at(sent, rate) == pytest.approx(held_seconds, abs=0.25), (
        "the audio at the model boundary must last as long as the control was held — 16 kHz "
        "bytes sent as-is last two thirds of it"
    )


# --- dev 2026-10-14: no empty append, and one refused chunk does not cost the session ------------

_EMPTY_AUDIO_ERROR = {
    "type": "error",
    "event_id": "e1",
    "error": {
        "type": "invalid_request_error",
        "code": "invalid_value",
        "message": (
            "Invalid 'audio'. Expected base64-encoded audio bytes (mono PCM16 at 24kHz) but got "
            "empty bytes."
        ),
        "param": "audio",
    },
}


async def _press_and_release(
    stages: Any, worker: Any, sent_events: list[Any], audio: bytes
) -> None:
    from pipecat.services.openai.realtime import events as realtime_events

    commits = len(_indices(sent_events, realtime_events.InputAudioBufferCommitEvent))
    await worker.queue_frame(_pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM)
    await asyncio.sleep(0.05)
    await _speak(stages, audio)
    await worker.queue_frame(_pushed_to_talk("push_to_talk_stop", "m2"), FrameDirection.DOWNSTREAM)
    await _wait_for(
        lambda: len(_indices(sent_events, realtime_events.InputAudioBufferCommitEvent)) > commits
    )


async def test_a_press_never_sends_the_vendor_an_empty_append(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A press's fresh resampler returns nothing for its first input. Sent as it is, the vendor
    refuses the append ("got empty bytes") and the refusal ends the vendor session: on dev every
    press replaced it, and five replacements ended the call."""
    from pipecat.services.openai.realtime import events as realtime_events

    vendor = _FakeVendor()
    stages, worker, sent_events = await _realtime_worker_with_vendor(monkeypatch, vendor)

    async def _drive() -> None:
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 1)
        await _press_and_release(stages, worker, sent_events, _tone(1.0))
        await _press_and_release(stages, worker, sent_events, _tone(0.5))
        await asyncio.sleep(0.05)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    payloads = _audio_payloads(sent_events)
    assert payloads, "the presses' audio must actually have reached the vendor"
    assert all(audio for _i, audio in payloads), "an empty append is refused by the vendor"


async def test_a_replayed_hold_never_sends_the_new_session_an_empty_append(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The replay after a replacement starts its own fresh resampler: same first-input gap."""
    from pipecat.services.openai.realtime import events as realtime_events

    vendor = _FakeVendor(connect_delay=0.2)
    stages, worker, sent_events = await _realtime_worker_with_vendor(monkeypatch, vendor)

    async def _drive() -> None:
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 1)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await _speak(stages, _tone(0.5))
        vendor.sockets[0].hang_up()
        await asyncio.sleep(0.05)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m2"), FrameDirection.DOWNSTREAM
        )
        await _wait_for(lambda: _indices(sent_events, realtime_events.InputAudioBufferCommitEvent))
        await asyncio.sleep(0.05)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    updates = _indices(sent_events, realtime_events.SessionUpdateEvent)
    assert len(updates) == 2, "the vendor session must actually have been replaced"
    replayed = [audio for i, audio in _audio_payloads(sent_events) if i > updates[1]]
    assert replayed, "the hold must actually have been replayed to the new session"
    assert all(replayed), "an empty append is refused by the vendor"


async def test_a_refused_audio_chunk_keeps_the_vendor_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One refused chunk is a few milliseconds of audio; the session, the press and the
    conversation stay. The press still commits on the same session."""
    from pipecat.services.openai.realtime import events as realtime_events

    vendor = _FakeVendor()
    stages, worker, sent_events = await _realtime_worker_with_vendor(monkeypatch, vendor)

    async def _drive() -> None:
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 1)
        vendor.sockets[0].emit(_EMPTY_AUDIO_ERROR)
        await asyncio.sleep(0.1)
        await _press_and_release(stages, worker, sent_events, _tone(0.5))
        await asyncio.sleep(0.1)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert len(vendor.sockets) == 1, "a refused audio chunk must not replace the vendor session"
    assert len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 1


async def test_any_other_vendor_error_still_replaces_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins the boundary: only a refused audio chunk is spared."""
    from pipecat.services.openai.realtime import events as realtime_events

    vendor = _FakeVendor()
    stages, worker, sent_events = await _realtime_worker_with_vendor(monkeypatch, vendor)
    other = {**_EMPTY_AUDIO_ERROR, "error": {**_EMPTY_AUDIO_ERROR["error"], "param": "session"}}
    other["error"]["message"] = "Invalid 'session.voice'."

    async def _drive() -> None:
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 1)
        vendor.sockets[0].emit(other)
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 2)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert len(vendor.sockets) == 2, "a vendor error other than a refused chunk still replaces"
