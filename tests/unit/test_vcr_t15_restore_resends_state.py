"""T-15 (#199): a restored media path re-signals ready, and the call greets only on its first path.

Every row runs the voice service's real assembly: its real app and offer route, Pipecat's real
``SmallWebRTCRequestHandler``, real ``Settings``, the real ``_run_voice_session``, the real
``realtime_stages`` and ``build_pipeline``, a real ``PipelineTask``/``PipelineRunner`` (so Pipecat's
own RTVI processor and observer are in the pipeline) and the real ``SmallWebRTCTransport``. Only
three things are doubles, and each behaves like the vendor it stands in for:

* the peer connection (``SmallWebRTCConnection``): several handlers per event; a message sent
  while the data channel is not open is queued and flushed when it opens; ``renegotiate(
  restart_pc=True)`` fires ``disconnected``, closes the old path (dropping its queue, as Pipecat's
  ``_close`` does) and mints a NEW connection identifier in Pipecat's own shape. What the client
  receives is recorded with the connection identifier it arrived on;
* the OpenAI Realtime websocket (the probe and the vendor service's own): records every client
  event the service sends;
* the brain bridge, which no row here reaches.

A restart offer is Pipecat's own wire: ``{sdp, type, pc_id: <newest id>, restart_pc: true}`` with a
fresh permission naming the live call's subject and session id. The client does not send
``client-ready`` again on a restored path; the service signals ready by itself (FR-043).

FR-057 and EC-021 (card re-send, tap on a re-sent card) were withdrawn from the spec: #183 removed
action cards and the tapped confirm from voice. EC-022's row holds today and lives in this
module's ``_regression`` sibling.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.pipeline.task import PipelineTask

from concierge.config import get_settings
from concierge.transport.bridge import BridgeEvent
from concierge.transport.capacity import HeartbeatOutcome, SessionEndReport
from concierge.transport.runner import create_app

from ._helpers import mint_test_artifact, permission_verifier_for_tests

_CALLER = "caller-1"
_LEASE = "lease-1"
_GREETING = "Hi, you're through to Squoot."
_SPEECH_EVENTS = {"response.create", "conversation.item.create"}


@pytest.fixture(autouse=True)
def _settings(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
    monkeypatch.setenv("CONCIERGE_REALTIME_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setenv("CONCIERGE_VOICE_CONNECT_GREETING", "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@asynccontextmanager
async def _noop_lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield


async def _until(predicate: Any, *, seconds: float = 3.0) -> bool:
    for _ in range(int(seconds / 0.01)):
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return bool(predicate())


async def _settle(seconds: float = 0.3) -> None:
    await asyncio.sleep(seconds)


_PEER_NUMBERS = itertools.count(1)


def _pipecat_pc_id() -> str:
    """The shape Pipecat mints: ``f"{self.name}-{uuid4().hex}"``, its name carrying a ``#``."""
    return f"SmallWebRTCConnection#{next(_PEER_NUMBERS)}-{uuid.uuid4().hex}"


class _Channel:
    """One media path's data channel."""

    def __init__(self, peer: _Peer, pc_id: str) -> None:
        self.readyState = "connecting"
        self._peer = peer
        self._pc_id = pc_id

    def send(self, message: str) -> None:
        self._peer.received.append((self._pc_id, json.loads(message)))


class _Peer:
    """A ``SmallWebRTCConnection`` double that behaves like the vendor's (module docstring)."""

    def __init__(self) -> None:
        self.pc_id = _pipecat_pc_id()
        self.pc_ids = [self.pc_id]
        self._handlers: dict[str, list[Any]] = {}
        self._connected = False
        self._channel = _Channel(self, self.pc_id)
        self._queue: list[str] = []
        self.received: list[tuple[str, dict[str, Any]]] = []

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
        if self._connected:
            await self.fire("connected")

    async def renegotiate(self, *, sdp: str, type: str, restart_pc: bool = False) -> None:
        if restart_pc:
            await self.fire("disconnected")
            self._connected = False
            self._channel.readyState = "closed"
            self._queue.clear()
            self.pc_id = _pipecat_pc_id()
            self.pc_ids.append(self.pc_id)
            self._channel = _Channel(self, self.pc_id)

    def get_answer(self) -> dict[str, str]:
        return {"sdp": "answer-sdp", "type": "answer", "pc_id": self.pc_id}

    def audio_input_track(self) -> None:
        return None

    def video_input_track(self) -> None:
        return None

    def screen_video_input_track(self) -> None:
        return None

    def replace_audio_track(self, track: Any) -> None:
        return None

    def replace_video_track(self, track: Any) -> None:
        return None

    def send_app_message(self, message: Any) -> None:
        if self._channel.readyState == "open":
            self._channel.send(json.dumps(message))
        else:
            self._queue.append(json.dumps(message))

    async def come_up(self) -> None:
        """The media path connects with its data channel open; queued messages flush."""
        self._connected = True
        self._channel.readyState = "open"
        while self._queue:
            self._channel.send(self._queue.pop(0))
        await self.fire("connected")

    async def client_sends(self, message: dict[str, Any]) -> None:
        await self.fire("app-message", message)

    async def disconnect(self) -> None:
        self._connected = False
        self._channel.readyState = "closed"
        await self.fire("closed")

    def on_path(self, pc_id: str) -> list[dict[str, Any]]:
        return [message for path, message in self.received if path == pc_id]


class _VendorSocket:
    """The OpenAI Realtime websocket: records client events; the server stays silent."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self._closed = asyncio.Event()

    async def send(self, message: str) -> None:
        self.sent.append(json.loads(message))

    async def close(self) -> None:
        self._closed.set()

    def __aiter__(self) -> AsyncIterator[str]:
        return self._messages()

    async def _messages(self) -> AsyncIterator[str]:
        await self._closed.wait()
        return
        yield ""


class _Bridge:
    async def iter_turn(self, session_id: str, **kwargs: Any) -> AsyncIterator[BridgeEvent]:
        raise AssertionError("no row here reaches the brain")
        yield  # pragma: no cover

    async def end_session(self, session_id: str, *, bearer_token: str) -> None:
        return None


class _Reporter:
    async def report_ended(self, report: SessionEndReport) -> None:
        return None

    async def report_heartbeat(self, session_id: str) -> HeartbeatOutcome:
        return HeartbeatOutcome.RENEWED


def _is_bot_ready(message: dict[str, Any]) -> bool:
    return message.get("type") == "bot-ready"


class _VoiceCall:
    """One call through the voice service's real assembly (module docstring)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import concierge.transport.runner as runner_module

        self.peers: list[_Peer] = []
        self.sockets: list[_VendorSocket] = []
        self.tasks: list[Any] = []
        self._runner_module = runner_module
        self._sessions_before = set(runner_module._SESSION_TASKS)
        harness = self

        def _peer(**_kwargs: Any) -> _Peer:
            peer = _Peer()
            harness.peers.append(peer)
            return peer

        @asynccontextmanager
        async def _probe(*_args: Any, **_kwargs: Any) -> AsyncIterator[_VendorSocket]:
            yield _VendorSocket()

        async def _vendor(*_args: Any, **_kwargs: Any) -> _VendorSocket:
            socket = _VendorSocket()
            harness.sockets.append(socket)
            return socket

        class _RecordedTask(PipelineTask):  # type: ignore[misc]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self.queued: list[Any] = []
                harness.tasks.append(self)

            async def queue_frame(self, frame: Any, *args: Any, **kwargs: Any) -> None:
                self.queued.append(frame)
                await super().queue_frame(frame, *args, **kwargs)

        monkeypatch.setattr(
            "pipecat.transports.smallwebrtc.request_handler.SmallWebRTCConnection", _peer
        )
        monkeypatch.setattr("websockets.asyncio.client.connect", _probe)
        monkeypatch.setattr("pipecat.services.openai.realtime.llm.websocket_connect", _vendor)
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", _RecordedTask)
        self.app = create_app(
            lifespan_=_noop_lifespan,
            permission_verifier=permission_verifier_for_tests(),
            capacity_reporter=_Reporter(),
        )
        self.app.state.brain_bridge = _Bridge()
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://voice.test"
        )

    @property
    def peer(self) -> _Peer:
        assert len(self.peers) == 1, f"expected one connection, built {len(self.peers)}"
        return self.peers[0]

    @property
    def vendor(self) -> _VendorSocket:
        assert self.sockets, "the vendor session never opened"
        return self.sockets[-1]

    async def _offer(self, *, pc_id: str | None = None) -> httpx.Response:
        body: dict[str, Any] = {"sdp": "offer-sdp", "type": "offer"}
        if pc_id is not None:
            body["pc_id"] = pc_id
            body["restart_pc"] = True
        permission = mint_test_artifact(subject=_CALLER, sid=_LEASE, jti=uuid.uuid4().hex)
        return await self.client.post(
            "/webrtc/offer", json=body, headers={"X-Voice-Permission": permission}
        )

    async def start(self) -> _Peer:
        """A first offer, its pipeline running, its first path connected and the client ready."""
        response = await self._offer()
        assert response.status_code == 200, response.text
        assert await _until(lambda: bool(self.sockets) and bool(self.tasks)), "no pipeline ran"
        peer = self.peer
        await peer.come_up()
        await peer.client_sends(
            {
                "label": "rtvi-ai",
                "type": "client-ready",
                "id": uuid.uuid4().hex,
                "data": {"version": "1.0.0", "about": {"library": "squoot-ios"}},
            }
        )
        first = peer.pc_id
        assert await _until(lambda: any(map(_is_bot_ready, peer.on_path(first)))), (
            "the first path never got bot-ready"
        )
        await _settle()
        return peer

    async def restart(self) -> str:
        """A restart offer naming the call's newest connection identifier; returns the new id."""
        old = self.peer.pc_id
        response = await self._offer(pc_id=old)
        assert response.status_code == 200, response.text
        new = str(response.json()["pc_id"])
        assert new != old and new == self.peer.pc_id, "the restart minted no new connection id"
        return new

    async def restore(self) -> str:
        """The replaced path connects with its data channel open (restored)."""
        await self.peer.come_up()
        await _settle(0.5)
        return self.peer.pc_id

    def spoken_frames(self) -> list[str]:
        return [f.text for task in self.tasks for f in task.queued if isinstance(f, TTSSpeakFrame)]

    async def aclose(self) -> None:
        """Hang up and wait for the call's session task to finish."""
        with contextlib.suppress(Exception):
            if self.peers:
                await self.peers[0].client_sends(
                    {"label": "rtvi-ai", "type": "disconnect-bot", "id": uuid.uuid4().hex}
                )
        for task in self.tasks:
            with contextlib.suppress(Exception):
                await task.cancel()
        for _ in range(500):
            if not (self._runner_module._SESSION_TASKS - self._sessions_before):
                break
            await asyncio.sleep(0.01)
        await self.client.aclose()


# --- FR-043 -------------------------------------------------------------------------------------


async def test_tc054_ready_is_signalled_again_on_the_restored_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-043 (TC-054): after a restart offer is accepted and the new path is restored, the client
    receives bot-ready on the restored path — once — without having sent client-ready again."""
    call = _VoiceCall(monkeypatch)
    try:
        peer = await call.start()
        first = peer.pc_id
        assert sum(map(_is_bot_ready, peer.on_path(first))) == 1

        restored = await call.restart()
        await call.restore()
        await _until(lambda: any(map(_is_bot_ready, peer.on_path(restored))), seconds=2.0)

        on_restored = peer.on_path(restored)
        assert sum(map(_is_bot_ready, on_restored)) == 1, (
            f"bot-ready on the restored path: {sum(map(_is_bot_ready, on_restored))} "
            f"(messages there: {[m.get('type') for m in on_restored]})"
        )
    finally:
        await call.aclose()


# --- FR-056 / EC-011 ----------------------------------------------------------------------------


async def test_tc073a_the_greeting_is_spoken_only_on_the_first_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-056 (TC-073): with a greeting configured, the greeting is spoken once when the call
    first connects, and not again when its path is replaced and restored."""
    monkeypatch.setenv("CONCIERGE_VOICE_CONNECT_GREETING", _GREETING)
    get_settings.cache_clear()
    call = _VoiceCall(monkeypatch)
    try:
        await call.start()
        assert call.spoken_frames() == [_GREETING], "the first connection must greet once"

        await call.restart()
        await call.restore()

        assert call.spoken_frames().count(_GREETING) == 1, (
            f"greeting spoken {call.spoken_frames().count(_GREETING)} times; once is the rule"
        )
    finally:
        await call.aclose()


async def test_tc073b_nothing_is_spoken_on_a_restore_when_every_reply_was_heard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-011 (TC-073): a call that greeted on first connect and has no unheard reply speaks
    nothing on restore — no queued speech and no vendor speech request."""
    monkeypatch.setenv("CONCIERGE_VOICE_CONNECT_GREETING", _GREETING)
    get_settings.cache_clear()
    call = _VoiceCall(monkeypatch)
    try:
        await call.start()
        spoken_before = len(call.spoken_frames())
        assert spoken_before == 1, "the greeting is the injection this row measures from"
        vendor_before = len(call.vendor.sent)

        await call.restart()
        await call.restore()

        spoken_after = call.spoken_frames()[spoken_before:]
        vendor_after = [e.get("type") for e in call.vendor.sent[vendor_before:]]
        assert spoken_after == [], f"spoken on restore: {spoken_after}"
        assert not _SPEECH_EVENTS & set(vendor_after), f"vendor asked to speak: {vendor_after}"
    finally:
        await call.aclose()
