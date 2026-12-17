"""T-15 (#199) regression guard: a hold that expires during the grace window is not re-asked.

This row already holds today (nothing is re-spoken on a restore at all), so it is not locked as a
red row; it stays here so the re-speak work (#200, FR-053) cannot start re-asking an expired hold.

It runs the voice service's real assembly — real app and offer route, Pipecat's real
``SmallWebRTCRequestHandler``, real ``Settings``, ``_run_voice_session``, ``realtime_stages``,
``build_pipeline``, ``PipelineTask``/``PipelineRunner`` and ``SmallWebRTCTransport`` — with three
doubles that behave like their vendors:

* the peer connection (``SmallWebRTCConnection``): ``renegotiate(restart_pc=True)`` fires
  ``disconnected``, closes the old path (dropping its queue) and mints a NEW connection identifier
  in Pipecat's own shape; ``lose_network`` is a network loss, after which nothing sent on the old
  channel reaches the client (so the question is unheard);
* the OpenAI Realtime websocket: records every client event the service sends;
* the brain bridge: a delegated turn ends on a ``confirm`` event for the hold.

The hold is proposed the way the realtime agent proposes one: the agent calls
``ask_the_concierge`` (``run_function_calls`` on the real vendor service), the delegation reaches
the brain, and the brain's turn ends on a ``confirm``. Nothing reaches the network.

tests/unit/test_vcr_t15_restore_resends_state_regression.py (TC-100 EC-022 regression, installed from _spec, not locked)
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from pipecat.frames.frames import FunctionCallFromLLM, TTSSpeakFrame
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext

from concierge.api.events import EventType
from concierge.config import get_settings
from concierge.transport.bridge import BridgeEvent
from concierge.transport.capacity import HeartbeatOutcome, SessionEndReport
from concierge.transport.runner import create_app

from ._helpers import mint_test_artifact, permission_verifier_for_tests

_CALLER = "caller-1"
_LEASE = "lease-1"
_SUMMARY = "Shall I book a Men's Haircut at Sharp and Co. Barbers on Friday at 2 PM?"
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


def _hold(*, expires_in: float) -> dict[str, Any]:
    """A confirm payload in the brain's shape (``brain/graph.py``'s ``confirm`` node)."""
    return {
        "type": "confirm_booking",
        "hold_id": f"hold-{uuid.uuid4().hex}",
        "action": "create_booking",
        "summary": _SUMMARY,
        "expires_at": (datetime.now(UTC) + timedelta(seconds=expires_in)).isoformat(),
    }


class _Channel:
    """One media path's data channel."""

    def __init__(self, peer: _Peer, pc_id: str) -> None:
        self.readyState = "connecting"
        self.reaches_client = True
        self._peer = peer
        self._pc_id = pc_id

    def send(self, message: str) -> None:
        if self.reaches_client:
            self._peer.received.append((self._pc_id, json.loads(message)))
        else:
            self._peer.lost.append((self._pc_id, json.loads(message)))


class _Peer:
    """A ``SmallWebRTCConnection`` double that behaves like the vendor's (module docstring)."""

    def __init__(self) -> None:
        self.pc_id = _pipecat_pc_id()
        self._handlers: dict[str, list[Any]] = {}
        self._connected = False
        self._channel = _Channel(self, self.pc_id)
        self._queue: list[str] = []
        self.received: list[tuple[str, dict[str, Any]]] = []
        self.lost: list[tuple[str, dict[str, Any]]] = []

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

    def lose_network(self) -> None:
        """The network drops: the channel still reads open, but nothing reaches the client."""
        self._channel.reaches_client = False

    async def client_sends(self, message: dict[str, Any]) -> None:
        await self.fire("app-message", message)

    async def disconnect(self) -> None:
        self._connected = False
        self._channel.readyState = "closed"
        await self.fire("closed")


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
    """The brain bridge: a delegated turn ends on a ``confirm`` for ``hold``."""

    def __init__(self) -> None:
        self.hold: dict[str, Any] | None = None
        self.delegations: list[dict[str, Any]] = []

    async def iter_turn(self, session_id: str, **kwargs: Any) -> AsyncIterator[BridgeEvent]:
        self.delegations.append(kwargs)
        assert self.hold is not None
        yield BridgeEvent(EventType.CONFIRM, self.hold)
        yield BridgeEvent(EventType.DONE, {})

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
        import concierge.transport.pipeline as pipeline_module
        import concierge.transport.runner as runner_module

        self.peers: list[_Peer] = []
        self.sockets: list[_VendorSocket] = []
        self.stages: list[Any] = []
        self.tasks: list[Any] = []
        self.bridge = _Bridge()
        self._runner_module = runner_module
        self._sessions_before = set(runner_module._SESSION_TASKS)
        harness = self
        real_realtime_stages = pipeline_module.realtime_stages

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

        async def _realtime_stages(**kwargs: Any) -> Any:
            stages = await real_realtime_stages(**kwargs)
            harness.stages.append(stages)
            return stages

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
        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stages)
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", _RecordedTask)
        self.app = create_app(
            lifespan_=_noop_lifespan,
            permission_verifier=permission_verifier_for_tests(),
            capacity_reporter=_Reporter(),
        )
        self.app.state.brain_bridge = self.bridge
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
        assert await _until(lambda: any(_is_bot_ready(m) for _, m in peer.received)), (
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

    async def propose_hold(self, hold: dict[str, Any]) -> None:
        """The agent delegates; the brain's turn ends on a ``confirm`` for ``hold``."""
        self.bridge.hold = hold
        llm = self.stages[-1].realtime_llm
        await llm.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name="ask_the_concierge",
                    tool_call_id=f"call_{uuid.uuid4().hex[:24]}",
                    arguments={"request": "Book a men's haircut at Sharp and Co. on Friday at 2"},
                    context=LLMContext(),
                )
            ]
        )
        assert await _until(lambda: len(self.bridge.delegations) == 1), "no delegation ran"
        await _settle()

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


def _asks(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The vendor client events that carry the hold's question."""
    return [e for e in events if e.get("type") in _SPEECH_EVENTS and _SUMMARY in json.dumps(e)]


# --- EC-022 -------------------------------------------------------------------------------------


async def test_tc100_a_hold_that_expires_in_the_grace_window_is_not_re_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-022 (TC-100): a hold whose question went out while the network was down (unheard), and
    which expires while the path is down, is no longer open: on restore its question is not
    re-spoken. (The latest unheard reply's re-speak is FR-053's, #200 — out of scope here.)"""
    call = _VoiceCall(monkeypatch)
    try:
        peer = await call.start()
        hold = _hold(expires_in=0.8)

        peer.lose_network()
        await call.propose_hold(hold)
        assert _asks(call.vendor.sent), (
            "the hold's question never reached the agent, so its absence on restore proves nothing"
        )

        await call.restart()
        vendor_before = len(call.vendor.sent)
        await asyncio.sleep(1.0)  # the hold expires while the path is down
        await call.restore()

        re_asked = _asks(call.vendor.sent[vendor_before:])
        assert re_asked == [], f"the expired hold's question was re-spoken: {re_asked}"
        assert not [t for t in call.spoken_frames() if _SUMMARY in t], (
            "the expired hold's question was queued as speech on restore"
        )
    finally:
        await call.aclose()
