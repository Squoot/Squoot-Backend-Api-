"""T-18 (#202): a push-to-talk press its media path's loss cut short is discarded, never a turn.

A caller holds the control and speaks; the media path goes down before the release. That press's
audio is dropped — the vendor's input buffer is cleared, and nothing more of the press reaches the
vendor — and when the path is restored no turn is ever sent for it, even when the client's release
for it arrives afterwards. A fresh press after the restore is a turn as usual.

Everything runs through the voice service's real app, its real offer route, Pipecat's real
``SmallWebRTCRequestHandler``, real ``Settings``, the real ``_run_voice_session``, the real
``realtime_stages`` and ``build_pipeline`` and Pipecat's real pipeline task and runner. Only the
peer connection, the vendor's websocket and the brain bridge's HTTP client are doubles; nothing
reaches the network. The caller's control messages arrive the way the client sends them, as RTVI
``client-message`` app messages on the data channel, and microphone audio leaves the input
transport the way Pipecat's WebRTC reader hands it on (``push_audio_frame``).

A turn sent to the model is the vendor's input-buffer commit (``input_audio_buffer.commit``): with
the vendor's turn detection off, the release's commit is what makes it transcribe and answer.

The media path goes down in two ways here (the glossary's media-down moment): the path closes with
no hang-up, or an authorized restart offer arrives. A restart offer is Pipecat's own wire: the body
names the path's connection identifier (``pc_id``) and asks for a new peer (``restart_pc: true``),
with a fresh permission naming the live call's subject and session id. Pipecat's
``renegotiate(restart_pc=True)`` fires ``disconnected`` and mints a NEW connection identifier on
the same connection object; the double does exactly that. The path is restored when it comes up
again with its data channel open (``connected``).
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from pipecat.frames.frames import InputAudioRawFrame
from pipecat.services.openai.realtime import events as realtime_events

from concierge.config import get_settings
from concierge.transport.bridge import BrainBridge
from concierge.transport.capacity import HeartbeatOutcome, SessionEndReport
from concierge.transport.runner import create_app

from ._helpers import mint_test_artifact, permission_verifier_for_tests

_CALLER = "caller-1"
_LEASE = "lease-1"
_SAMPLE_RATE = 16_000
# One second of 16-bit mono speech: well over the 0.3 s a release needs to commit.
_PRESS_AUDIO = b"\x11\x07" * _SAMPLE_RATE


@pytest.fixture(autouse=True)
def _settings(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
    monkeypatch.setenv("CONCIERGE_REALTIME_API_KEY", "rt-key")
    monkeypatch.setenv("CONCIERGE_VOICE_CONNECT_GREETING", "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@asynccontextmanager
async def _noop_lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield


async def _until(predicate: Callable[[], bool], what: str, *, seconds: float = 3.0) -> None:
    for _ in range(int(seconds / 0.01)):
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"never happened: {what}")


async def _settle(seconds: float = 0.3) -> None:
    await asyncio.sleep(seconds)


def _permission() -> dict[str, str]:
    """A fresh, really signed permission for one offer, naming the call's subject and session id."""
    return {
        "X-Voice-Permission": mint_test_artifact(subject=_CALLER, sid=_LEASE, jti=uuid.uuid4().hex)
    }


_PEER_NUMBERS = itertools.count(1)


def _pipecat_pc_id() -> str:
    """The shape Pipecat mints: ``f"{self.name}-{uuid4().hex}"``, its name carrying a ``#``."""
    return f"SmallWebRTCConnection#{next(_PEER_NUMBERS)}-{uuid.uuid4().hex}"


class _DataChannel:
    def __init__(self) -> None:
        self.readyState = "connecting"


class _Peer:
    """A ``SmallWebRTCConnection`` double that behaves like the vendor's: several handlers per
    event (the runner's, the transport's, Pipecat's request handler's); ``renegotiate(restart_pc=
    True)`` fires ``disconnected``, drops the old path and mints a new pc_id; a path that closes
    fires ``closed``; a path that comes up fires ``connected``; a data-channel message fires
    ``app-message`` with the parsed message. It carries no media tracks."""

    def __init__(self, **_kwargs: Any) -> None:
        self.pc_id = _pipecat_pc_id()
        self._handlers: dict[str, list[Any]] = {}
        self._connected = False
        self._data_channel = _DataChannel()
        self.sent_app_messages: list[Any] = []

    def event_handler(self, name: str) -> Any:
        def _register(fn: Any) -> Any:
            self._handlers.setdefault(name, []).append(fn)
            return fn

        return _register

    async def fire(self, name: str, *args: Any) -> None:
        for handler in list(self._handlers.get(name, [])):
            await handler(self, *args)

    def is_connected(self) -> bool:
        return self._connected

    async def initialize(self, *, sdp: str, type: str) -> None:
        return None

    async def connect(self) -> None:
        return None

    async def renegotiate(self, *, sdp: str, type: str, restart_pc: bool = False) -> None:
        if restart_pc:
            await self.fire("disconnected")
            self._connected = False
            self._data_channel = _DataChannel()
            self.pc_id = _pipecat_pc_id()

    def get_answer(self) -> dict[str, str]:
        return {"sdp": "answer-sdp", "type": "answer", "pc_id": self.pc_id}

    def audio_input_track(self) -> None:
        return None

    def video_input_track(self) -> None:
        return None

    def screen_video_input_track(self) -> None:
        return None

    def replace_audio_track(self, _track: Any) -> None:
        return None

    def replace_video_track(self, _track: Any) -> None:
        return None

    def send_app_message(self, message: Any) -> None:
        self.sent_app_messages.append(message)

    async def come_up(self) -> None:
        """The media path connects with its data channel open."""
        self._connected = True
        self._data_channel.readyState = "open"
        await self.fire("connected")

    async def drop(self) -> None:
        """The media path closes with no hang-up message (a network loss)."""
        self._connected = False
        self._data_channel.readyState = "closed"
        await self.fire("closed")

    async def disconnect(self) -> None:
        await self.drop()

    async def client_message(self, message_type: str) -> None:
        """The client's RTVI ``client-message`` on the data channel, as the iOS control sends it."""
        await self.fire(
            "app-message",
            {
                "label": "rtvi-ai",
                "type": "client-message",
                "id": uuid.uuid4().hex,
                "data": {"t": message_type, "d": {}},
            },
        )


class _FakeVendorSocket:
    """One vendor websocket: the receive loop iterates server events until the socket closes."""

    def __init__(self) -> None:
        self._inbox: asyncio.Queue[str | None] = asyncio.Queue()

    async def send(self, _data: str) -> None:
        return None

    async def close(self) -> None:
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


class _FakeVendor:
    """Each connect opens a socket that announces and confirms its session, like OpenAI does."""

    def __init__(self) -> None:
        self.sockets: list[_FakeVendorSocket] = []

    async def connect(self, *_args: Any, **_kwargs: Any) -> _FakeVendorSocket:
        socket = _FakeVendorSocket()
        number = len(self.sockets) + 1
        session = {"type": "realtime"}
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


class _Reporter:
    def __init__(self) -> None:
        self.reports: list[SessionEndReport] = []

    async def report_ended(self, report: SessionEndReport) -> None:
        self.reports.append(report)

    async def report_heartbeat(self, session_id: str) -> HeartbeatOutcome:
        return HeartbeatOutcome.RENEWED


class _VoiceCall:
    """One call through the voice app's real offer endpoint and the real pipeline under it, with
    every event the vendor service sends recorded in order."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import pipecat.pipeline.task as pipecat_task

        import concierge.transport.pipeline as pipeline_module
        import concierge.transport.runner as runner_module

        self.peers: list[_Peer] = []
        self.stages: list[Any] = []
        self.tasks: list[Any] = []
        self.sent: list[Any] = []
        self.vendor = _FakeVendor()
        self.reporter = _Reporter()
        self._runner_module = runner_module
        self._sessions_before = set(runner_module._SESSION_TASKS)
        harness = self
        real_realtime_stages = pipeline_module.realtime_stages
        real_task = pipecat_task.PipelineTask

        def _peer(**kwargs: Any) -> _Peer:
            peer = _Peer(**kwargs)
            harness.peers.append(peer)
            return peer

        async def _recording_realtime_stages(**kwargs: Any) -> Any:
            stages = await real_realtime_stages(**kwargs)

            async def _record(event: Any) -> None:
                harness.sent.append(event)

            stages.realtime_llm.send_client_event = _record
            harness.stages.append(stages)
            return stages

        class _RecordingTask(real_task):  # type: ignore[misc, valid-type]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                harness.tasks.append(self)

        monkeypatch.setattr(
            "pipecat.transports.smallwebrtc.request_handler.SmallWebRTCConnection", _peer
        )
        monkeypatch.setattr(
            "websockets.asyncio.client.connect", lambda *_a, **_k: _FakeProbeConnection()
        )
        monkeypatch.setattr(
            "pipecat.services.openai.realtime.llm.websocket_connect", self.vendor.connect
        )
        monkeypatch.setattr(pipeline_module, "realtime_stages", _recording_realtime_stages)
        monkeypatch.setattr(pipecat_task, "PipelineTask", _RecordingTask)

        self.app = create_app(
            lifespan_=_noop_lifespan,
            permission_verifier=permission_verifier_for_tests(),
            capacity_reporter=self.reporter,
        )
        self.app.state.brain_bridge = BrainBridge("http://brain.test", client=AsyncMock())
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://voice.test"
        )

    @property
    def peer(self) -> _Peer:
        return self.peers[0]

    async def post(self, *, pc_id: str | None = None, restart: bool = False) -> httpx.Response:
        body: dict[str, Any] = {"sdp": "offer-sdp", "type": "offer"}
        if pc_id is not None:
            body["pc_id"] = pc_id
        if restart:
            body["restart_pc"] = True
        return await self.client.post("/webrtc/offer", json=body, headers=_permission())

    async def start(self) -> None:
        """A first offer, answered; its media path connected and the vendor session ready."""
        response = await self.post()
        assert response.status_code == 200, response.text
        await _until(lambda: bool(self.stages) and bool(self.tasks), "the call's pipeline built")
        await _until(
            lambda: self.count(realtime_events.SessionUpdateEvent) >= 1,
            "the vendor session configured",
        )
        await self.peer.come_up()
        await _settle()

    async def restart(self) -> httpx.Response:
        """A restart offer naming the call's newest connection identifier."""
        return await self.post(pc_id=self.peer.pc_id, restart=True)

    async def caller_audio(self, payload: bytes) -> None:
        """Microphone audio out of the input transport, the way Pipecat's WebRTC reader hands it."""
        await (
            self.stages[0]
            .transport.input()
            .push_audio_frame(InputAudioRawFrame(payload, sample_rate=_SAMPLE_RATE, num_channels=1))
        )
        await _settle(0.1)

    async def press_with_audio(self) -> None:
        """The caller presses the control and speaks; the speech reaches the vendor's buffer."""
        await self.peer.client_message("push_to_talk_start")
        await _settle(0.1)
        appended = self.count(realtime_events.InputAudioBufferAppendEvent)
        await self.caller_audio(_PRESS_AUDIO)
        await _until(
            lambda: self.count(realtime_events.InputAudioBufferAppendEvent) > appended,
            "the press's audio reached the vendor",
        )

    def count(self, event_type: type, *, since: int = 0) -> int:
        return sum(1 for event in self.sent[since:] if isinstance(event, event_type))

    async def aclose(self) -> None:
        for _ in range(500):  # ~5s
            ours = self._runner_module._SESSION_TASKS - self._sessions_before
            if not ours:
                break
            for task in self.tasks:
                with contextlib.suppress(Exception):
                    await task.cancel()
            await asyncio.sleep(0.01)
        await self.client.aclose()


# --- FR-020 -------------------------------------------------------------------------------------


async def test_tc020a_a_press_cut_by_a_restart_offer_has_its_audio_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-020 (TC-020): an open press with audio, then the media path goes down (an authorized
    restart offer arrives): the press's audio is dropped — the vendor's input buffer is cleared,
    and the press's audio still arriving once the path is restored never reaches the vendor."""
    call = _VoiceCall(monkeypatch)
    try:
        await call.start()
        await call.press_with_audio()

        down_at = len(call.sent)
        response = await call.restart()
        assert response.status_code == 200, response.text
        await _settle()
        await call.peer.come_up()
        await _settle()
        # The caller is still holding the control the path loss cut short: their audio goes on.
        await call.caller_audio(_PRESS_AUDIO)
        await _settle()

        assert call.count(realtime_events.InputAudioBufferClearEvent, since=down_at) >= 1, (
            "the cut press's audio was left in the vendor's input buffer"
        )
        assert call.count(realtime_events.InputAudioBufferAppendEvent, since=down_at) == 0, (
            "audio of the press the path loss cut short still reached the vendor"
        )
        assert call.count(realtime_events.InputAudioBufferCommitEvent) == 0
    finally:
        await call.aclose()


async def test_tc020b_a_press_cut_by_a_closed_path_has_its_audio_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-020 (TC-020): an open press with audio, then the media path closes with no hang-up: the
    press's audio is dropped — the vendor's input buffer is cleared, and it is never committed."""
    call = _VoiceCall(monkeypatch)
    try:
        await call.start()
        await call.press_with_audio()

        down_at = len(call.sent)
        await call.peer.drop()
        await _settle()

        assert call.count(realtime_events.InputAudioBufferClearEvent, since=down_at) >= 1, (
            "the cut press's audio was left in the vendor's input buffer"
        )
        assert call.count(realtime_events.InputAudioBufferAppendEvent, since=down_at) == 0
        assert call.count(realtime_events.InputAudioBufferCommitEvent) == 0
    finally:
        await call.aclose()


# --- FR-021 -------------------------------------------------------------------------------------


async def test_tc021_no_turn_is_sent_for_a_press_the_path_loss_cut_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-021 (TC-021): an open press with audio, the media path goes down (a restart offer) and
    is restored, and the client's release for that press arrives: no turn was sent to the model
    for it. A fresh press after the restore is still a turn — exactly one commit, its own."""
    call = _VoiceCall(monkeypatch)
    try:
        await call.start()
        await call.press_with_audio()

        response = await call.restart()
        assert response.status_code == 200, response.text
        await _settle()
        await call.peer.come_up()
        await _settle()
        await call.peer.client_message("push_to_talk_stop")
        await _settle()

        assert call.count(realtime_events.InputAudioBufferCommitEvent) == 0, (
            "a turn was sent to the model for the press the path loss cut short"
        )

        # The call carries on: the next press is a turn as usual, and only its own.
        fresh_at = len(call.sent)
        await call.press_with_audio()
        await call.peer.client_message("push_to_talk_stop")
        await _until(
            lambda: call.count(realtime_events.InputAudioBufferCommitEvent) >= 1,
            "the fresh press after the restore committed",
        )
        await _settle()
        assert call.count(realtime_events.InputAudioBufferCommitEvent) == 1
        assert call.count(realtime_events.InputAudioBufferCommitEvent, since=fresh_at) == 1
    finally:
        await call.aclose()
