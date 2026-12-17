"""T-22 regression guards: endings that already record one cause, once, today (FR-031, INV-005).

Not locked: these hold before T-22 is built and must keep holding after it. A hang-up, a
replacement, a lost lease, the duration cap and a pipeline error each end a call that was never
replaced with exactly one end record and one backend release naming the same cause, and a path
declared dead whose pings come back is not a close cause. The harness is the one
``test_vcr_t22_close_cause_count.py`` uses, copied: the real voice app, offer route, Pipecat
request handler and connection, and ``_run_voice_session``, with the pipeline under it a double.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
import jwt
import pytest
from aiortc import RTCSessionDescription
from fastapi import FastAPI
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pyee.asyncio import AsyncIOEventEmitter

from concierge.config import get_settings
from concierge.transport.capacity import HttpCapacityReporter
from concierge.transport.runner import create_app

from ._helpers import mint_test_artifact, permission_verifier_for_tests

_REAL_MONOTONIC = time.monotonic
_REAL_TIME = time.time

# A parseable data-channel-only offer: nothing here is negotiated (the answer is canned), but an
# offer the service inspects must still look like one.
_OFFER_SDP = (
    "v=0\r\n"
    "o=- 4611731400430051336 2 IN IP4 127.0.0.1\r\n"
    "s=-\r\n"
    "t=0 0\r\n"
    "a=group:BUNDLE 0\r\n"
    "m=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\n"
    "c=IN IP4 0.0.0.0\r\n"
    "a=mid:0\r\n"
    "a=ice-ufrag:Ab12\r\n"
    "a=ice-pwd:abcdefghijklmnopqrstuvwx\r\n"
    "a=fingerprint:sha-256 " + ":".join(["AB"] * 32) + "\r\n"
    "a=setup:actpass\r\n"
    "a=sctp-port:5000\r\n"
)
_ANSWER_SDP = "v=0\r\n"
_BRAIN_KEY = "t22-brain-signing-key-not-checked-here"
_GRACE_PLUS_SLACK = 135.0  # the 120 s default grace window, plus slack
_CONNECT_TIMEOUT_PLUS_SLACK = 17.0  # voice_connect_timeout_seconds (15 s), plus slack
_RESTART_LIMIT = 20


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Any:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@asynccontextmanager
async def _noop_lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield


async def _until(predicate: Callable[[], bool], what: str) -> None:
    for _ in range(400):  # ~2 s of real time
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError(f"never happened: {what}")


class _Anything:
    """Whatever the call assembly reaches for on a pipeline double that these tests do not look
    at: callable, awaitable, usable as a decorator, and every attribute is another one."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return _Anything()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return _Anything()

    def __await__(self) -> Any:
        return iter(())


class _Stages(_Anything):
    def __init__(self, connection: Any) -> None:
        self.connection = connection


class _Task(_Anything):
    """The ``PipelineTask`` double: remembers which connection its pipeline was built on."""

    def __init__(self, pipeline: Any = None, *_args: Any, **_kwargs: Any) -> None:
        self.connection = getattr(pipeline, "__dict__", {}).get("connection")
        self.wake = asyncio.Event()
        self.failed = False
        self.running = False
        self.returned = False

    async def cancel(self, *_args: Any, **_kwargs: Any) -> None:
        self.wake.set()

    async def queue_frame(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    async def queue_frames(self, *_args: Any, **_kwargs: Any) -> None:
        return None


class _Runner:
    """The ``PipelineRunner`` double: a pipeline runs until cancelled, hung up or failed."""

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    async def run(self, task: _Task) -> None:
        task.running = True
        try:
            await task.wake.wait()
            if task.failed:
                raise RuntimeError("the pipeline failed")
        finally:
            task.returned = True


class _Channel(AsyncIOEventEmitter):
    """A data channel the caller opened: already open when it arrives, as aiortc delivers one."""

    readyState = "open"
    label = "pipecat"

    def send(self, _data: Any) -> None:
        return None


class _Backend:
    """squoot_be's voice session routes: releases are recorded, heartbeats renew unless the
    lease was taken away."""

    def __init__(self) -> None:
        self.releases: list[dict[str, Any]] = []
        self.lost: set[str] = set()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.content:  # a release; a heartbeat has no body
            self.releases.append(json.loads(request.content))
            return httpx.Response(200, json={})
        sid = request.url.path.rstrip("/").split("/")[-2]
        return httpx.Response(404 if sid in self.lost else 200, json={})

    def reasons_for(self, session_id: str) -> list[str]:
        return [str(r.get("reason")) for r in self.releases if r.get("session_id") == session_id]


class _FlowLog(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.lines: list[dict[str, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        words = record.getMessage().split()
        if words and words[0] == "call_flow":
            self.lines.append(dict(w.split("=", 1) for w in words[1:] if "=" in w))

    def ends(self) -> list[dict[str, str]]:
        return [line for line in self.lines if line.get("event") == "session_end"]


class _Call:
    def __init__(self, subject: str, sid: str | None, act_ttl: float) -> None:
        self.subject = subject
        self.sid = sid
        self.act_ttl = act_ttl
        self.pc_ids: list[str] = []
        self.channel: _Channel | None = None
        self.alive = False  # pinging once the path is restored

    @property
    def release_id(self) -> str:
        # A call with no backend lease is tracked and reported under its first pc_id.
        return self.sid or self.pc_ids[0]


class _Voice:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, env: dict[str, str]) -> None:
        import concierge.transport.runner as runner_module

        self._runner_module = runner_module
        self.offset = 0.0
        monkeypatch.setattr(time, "monotonic", lambda: _REAL_MONOTONIC() + self.offset)
        monkeypatch.setattr(time, "time", lambda: _REAL_TIME() + self.offset)
        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
        monkeypatch.setenv("CONCIERGE_VOICE_STUN_SERVERS", "")
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        get_settings.cache_clear()

        self.paths: list[Any] = []
        self.tasks: list[_Task] = []
        self.calls: list[_Call] = []
        harness = self

        class _Path(SmallWebRTCConnection):  # type: ignore[misc]
            """Pipecat's own connection, which never gathers ICE and answers with a canned SDP."""

            def __init__(self, ice_servers: Any = None, connection_timeout_secs: int = 60) -> None:
                self.history: list[str] = []
                super().__init__(ice_servers=None, connection_timeout_secs=connection_timeout_secs)
                harness.paths.append(self)

            def _initialize(self) -> None:
                super()._initialize()
                self.history.append(self._pc_id)

            async def _create_answer(self, sdp: str, type: str) -> None:
                self._answer = RTCSessionDescription(sdp=_ANSWER_SDP, type="answer")

        # Pipecat names a pc_id after the class (`SmallWebRTCConnection#0-<hex>`); keep that shape.
        _Path.__name__ = _Path.__qualname__ = SmallWebRTCConnection.__name__

        async def _stages(**kwargs: Any) -> _Stages:
            return _Stages(kwargs.get("webrtc_connection"))

        def _task(*args: Any, **kwargs: Any) -> _Task:
            task = _Task(*args, **kwargs)
            harness.tasks.append(task)
            return task

        monkeypatch.setattr(
            "pipecat.transports.smallwebrtc.request_handler.SmallWebRTCConnection", _Path
        )
        monkeypatch.setattr(
            "pipecat.transports.smallwebrtc.connection.SmallWebRTCConnection", _Path
        )
        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _stages)
        monkeypatch.setattr(
            "concierge.transport.pipeline.build_pipeline", lambda stages, *_a, **_k: stages
        )
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", _task)
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _Runner)

        self.backend = _Backend()
        self._backend_client = httpx.AsyncClient(transport=httpx.MockTransport(self.backend))
        reporter = HttpCapacityReporter(
            "http://squoot-be.test",
            client=self._backend_client,
            service_secret="t22-service-secret",
        )
        self.app = create_app(
            lifespan_=_noop_lifespan,
            permission_verifier=permission_verifier_for_tests(),
            capacity_reporter=reporter,
        )
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://voice.test"
        )
        self.flow = _FlowLog()
        self._flow_logger = logging.getLogger("concierge.call_flow")
        self._flow_level = self._flow_logger.level
        self._flow_logger.setLevel(logging.INFO)
        self._flow_logger.addHandler(self.flow)
        self._sessions_before = set(runner_module._SESSION_TASKS)

    async def settle(self) -> None:
        for _ in range(40):
            await asyncio.sleep(0)

    async def advance(self, seconds: float, *, step: float = 0.5) -> None:
        """Move the clock, pinging on every restored path as the caller's app does."""
        moved = 0.0
        while moved < seconds:
            self.offset += step
            moved += step
            for call in self.calls:
                if call.alive and call.channel is not None:
                    call.channel.emit("message", "ping")
            await self.settle()

    def _permission(self, call: _Call) -> str:
        act = jwt.encode(
            {"sub": call.subject, "exp": time.time() + call.act_ttl}, _BRAIN_KEY, algorithm="HS256"
        )
        claims: dict[str, object] = {"iat": _REAL_TIME(), "jti": uuid.uuid4().hex}
        if call.sid:
            claims["sid"] = call.sid
        return mint_test_artifact(subject=call.subject, access_token=act, **claims)

    async def dial(
        self,
        *,
        subject: str = "caller-1",
        sid: str | None = "lease-1",
        resume_from: str | None = None,
        act_ttl: float = 100_000.0,
    ) -> _Call:
        call = _Call(subject, sid, act_ttl)
        headers = {"X-Voice-Permission": self._permission(call)}
        if resume_from is not None:
            headers["X-Voice-Resume-From"] = resume_from
        response = await self.client.post(
            "/webrtc/offer", json={"sdp": _OFFER_SDP, "type": "offer"}, headers=headers
        )
        assert response.status_code == 200, response.text
        call.pc_ids.append(str(response.json()["pc_id"]))
        self.calls.append(call)
        await self.settle()
        return call

    async def restart(self, call: _Call) -> httpx.Response:
        call.alive = False
        response = await self.client.post(
            "/webrtc/offer",
            json={"sdp": _OFFER_SDP, "type": "offer", "pc_id": call.pc_ids[-1], "restart_pc": True},
            headers={"X-Voice-Permission": self._permission(call)},
        )
        if response.status_code == 200:
            call.pc_ids.append(str(response.json()["pc_id"]))
        await self.settle()
        return response

    def path_of(self, call: _Call) -> Any:
        newest = call.pc_ids[-1]
        holding = [p for p in self.paths if p.pc_id == newest] or [
            p for p in self.paths if newest in p.history
        ]
        assert holding, f"no connection holds {newest}"
        return holding[-1]

    def _paths_of(self, call: _Call) -> list[Any]:
        return [p for p in self.paths if set(p.history) & set(call.pc_ids)]

    def _running_tasks_of(self, call: _Call) -> list[_Task]:
        paths = self._paths_of(call)
        return [t for t in self.tasks if any(t.connection is p for p in paths)]

    async def restore(self, call: _Call) -> None:
        """The newest path comes up: data channel open, a sign of life, then ``connected``."""
        path = self.path_of(call)
        channel = _Channel()
        path._pc.emit("datachannel", channel)
        channel.emit("message", "ping")
        await self.settle()
        path._connect_invoked = True
        await path._call_event_handler("connected")
        call.channel = channel
        call.alive = True
        await self.settle()

    async def lose_path(self, call: _Call) -> None:
        """The path drops with no hang-up: Pipecat reports ``closed``."""
        call.alive = False
        await self.path_of(call).pc.close()
        await self.settle()

    async def hang_up(self, call: _Call) -> None:
        """The caller hangs up: the pipeline ends on its own, then the peer closes."""
        call.alive = False
        tasks = self._running_tasks_of(call)
        assert tasks, "no pipeline was ever built for this call"
        for task in tasks:
            task.wake.set()
        await _until(
            lambda: all(t.returned or not t.running for t in tasks), "the pipeline returned"
        )
        for path in self._paths_of(call):
            if path.pc.connectionState != "closed":
                await path.disconnect()
        await self.settle()

    async def fail(self, call: _Call) -> None:
        # Whatever pipeline the call still runs fails; a call already ended has none to fail.
        for task in [t for t in self._running_tasks_of(call) if not t.returned]:
            task.failed = True
            task.wake.set()
        await self.settle()

    async def aclose(self) -> None:
        for task in self.tasks:
            task.wake.set()
        for path in self.paths:
            if path.pc.connectionState != "closed":
                with contextlib.suppress(Exception):
                    await path.disconnect()
        ours = self._runner_module._SESSION_TASKS - self._sessions_before
        if ours:
            await asyncio.wait(ours, timeout=5.0)
        for path in self.paths:
            pending = getattr(path, "_renegotiation_task", None)
            if pending is not None:
                pending.cancel()
        await self.settle()
        await self.client.aclose()
        await self._backend_client.aclose()
        self._flow_logger.removeHandler(self.flow)
        self._flow_logger.setLevel(self._flow_level)


@asynccontextmanager
async def _voice(monkeypatch: pytest.MonkeyPatch, **env: str) -> AsyncIterator[_Voice]:
    voice = _Voice(monkeypatch, env)
    try:
        yield voice
    finally:
        await voice.aclose()


async def _assert_ended_once(voice: _Voice, call: _Call, cause: str) -> dict[str, str]:
    """Exactly one end record, for this call, naming ``cause``; exactly one release, the same."""
    await _until(lambda: len(voice.flow.ends()) >= 1, f"an end record ({cause})")
    await voice.advance(2.0)  # anything late (a second close, a stray watcher) lands now
    ends = voice.flow.ends()
    assert len(ends) == 1, f"expected one end record, got {ends}"
    [end] = ends
    assert end.get("call_id") in call.pc_ids, f"end record names another call: {end}"
    assert end.get("reason") == cause, f"end record cause {end.get('reason')!r}, want {cause!r}"
    assert voice.backend.reasons_for(call.release_id) == [cause], (
        f"backend releases for {call.release_id}: {voice.backend.releases}"
    )
    return end


async def _replace_paths(voice: _Voice, call: _Call, replacements: int) -> None:
    """Drop the path, restart it and restore it, ``replacements`` times."""
    for _ in range(replacements):
        await voice.lose_path(call)
        response = await voice.restart(call)
        assert response.status_code == 200, response.text
        await voice.restore(call)


async def _end_by(voice: _Voice, path: str, replacements: int) -> tuple[_Call, str]:
    """Run one call to its end by ``path`` after ``replacements`` replaced paths; return the call
    and the cause its end must name."""
    if path == "connect_timeout":
        call = await voice.dial()
        for _ in range(replacements):  # restarts before any path ever connected
            response = await voice.restart(call)
            assert response.status_code == 200, response.text
        await voice.advance(_CONNECT_TIMEOUT_PLUS_SLACK)
        return call, "connect_timeout"
    call = await voice.dial()
    await voice.restore(call)
    await _replace_paths(voice, call, replacements)
    if path == "hang_up":
        await voice.hang_up(call)
        return call, "client_closed"
    if path == "grace_expired":
        await voice.lose_path(call)
        await voice.advance(_GRACE_PLUS_SLACK)
        return call, "grace_expired"
    if path == "resumed_elsewhere":
        await voice.lose_path(call)
        await voice.dial(sid="lease-2", resume_from="lease-1")
        return call, "resumed_elsewhere"
    if path == "replaced":
        await voice.dial(sid="lease-2")
        return call, "replaced"
    if path == "lease_lost":
        voice.backend.lost.add("lease-1")
        await voice.advance(35.0)
        return call, "lease_lost"
    if path == "duration_cap":
        await voice.advance(310.0)
        return call, "duration_cap"
    assert path == "error", path
    await voice.fail(call)
    return call, "error"


# --- TC-031 (FR-031): the close cause ---------------------------------------------------------


async def test_tc031i_hang_up_is_client_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """FR-031 (TC-031): a caller who hangs up ends the call client_closed, on the record and the
    release alike."""
    async with _voice(monkeypatch) as voice:
        call = await voice.dial()
        await voice.restore(call)
        await voice.hang_up(call)
        await _assert_ended_once(voice, call, "client_closed")


@pytest.mark.parametrize("path", ["replaced", "lease_lost", "duration_cap", "error"])
async def test_tc031j_existing_end_reasons_unchanged(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """FR-031 (TC-031): each existing end reason is still the cause the record and the release
    name."""
    env = {"CONCIERGE_VOICE_MAX_SESSION_SECONDS": "300"} if path == "duration_cap" else {}
    async with _voice(monkeypatch, **env) as voice:
        call, cause = await _end_by(voice, path, 0)
        await _assert_ended_once(voice, call, cause)


async def test_tc031k_declared_dead_then_restored_by_pings_ends_client_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-031 (TC-031): a path declared dead whose pings come back is not a close cause; the call
    ends once, at the hang-up, as client_closed."""
    async with _voice(monkeypatch) as voice:
        call = await voice.dial()
        await voice.restore(call)
        await voice.advance(2.0)
        call.alive = False  # silence past the 3 s that declares the path dead
        await voice.advance(4.0)
        call.alive = True  # the pings resume on the same path
        await voice.advance(5.0)
        assert voice.flow.ends() == [], "the call ended before the caller hung up"
        await voice.hang_up(call)
        await _assert_ended_once(voice, call, "client_closed")


# --- TC-037 (INV-005): one end per call -------------------------------------------------------


@pytest.mark.parametrize("path", ["hang_up", "replaced", "lease_lost", "duration_cap", "error"])
async def test_tc037d_existing_paths_without_replacement_end_once(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """INV-005 (TC-037): a call never replaced, ending by an existing path, has exactly one end
    record and one release, naming the same single cause."""
    env = {"CONCIERGE_VOICE_MAX_SESSION_SECONDS": "300"} if path == "duration_cap" else {}
    async with _voice(monkeypatch, **env) as voice:
        call, cause = await _end_by(voice, path, 0)
        await _assert_ended_once(voice, call, cause)
