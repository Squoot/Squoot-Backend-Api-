"""voice-connection-resilience T-23 — no log line carries a caller's network address (FR-080), and
no application line about a connection carries an address or the caller's subject (FR-064).

Driven through the real assembly, the way the service runs: the voice app's real ``lifespan``
(``logging.basicConfig`` + ``configure_log_hygiene`` at ``CONCIERGE_LOG_LEVEL``), the real
``/webrtc/offer`` route, Pipecat's real ``SmallWebRTCRequestHandler`` and two real aiortc peers
in-process, so the media stack (aiortc/aioice, Pipecat over loguru) logs exactly what it would on a
live call. Only the vendor pipeline is stood in for — no OpenAI, no brain, no backend, no STUN.

Every line is captured where the service writes it: ``sys.stderr`` is swapped for a buffer before
the lifespan runs, so both basicConfig's stdlib handler and the loguru sink
``configure_log_hygiene`` installs write into it. A scrub has to hold on the service's own output,
not on a side sink a test adds.
"""

from __future__ import annotations

import asyncio
import io
import ipaddress
import logging
import re
import sys
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx
import jwt
import pytest
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

from concierge.config import get_settings
from concierge.observability import conversation_log as conversation_log_module
from concierge.transport import runner as runner_module
from concierge.transport.permission import (
    VOICE_ARTIFACT_AUDIENCE,
    VOICE_ARTIFACT_ISSUER,
    HmacPermissionVerifier,
)

loguru = pytest.importorskip("loguru", reason="the media stack logs through the voice extra")

_SECRET = "t23-unit-test-permission-secret"
_SUBJECT = "subj-t23-4c1d9e7a"
"""Distinctive, so a substring search for it cannot match anything else on a line."""
_LEASE = "lease-t23-8b2f61"
_CALLER_HTTP_ADDRESS = ("203.0.113.47", 51234)
"""The offer's HTTP peer (TEST-NET-3): the caller's address as the signaling request carries it."""

_IPV4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
_CANDIDATE = re.compile(r"candidate:|\btyp (?:host|srflx|prflx|relay)\b")


# --- fixtures ------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _restore_logging() -> Iterator[None]:
    """The lifespan (and uvicorn's own dictConfig) reconfigure process-wide logging; leave it as
    found."""
    get_settings.cache_clear()
    loggers = [logging.getLogger()] + [
        existing
        for existing in logging.root.manager.loggerDict.values()
        if isinstance(existing, logging.Logger)
    ]
    saved = {id(lg): (lg.level, list(lg.handlers), lg.propagate) for lg in loggers}
    yield
    for lg in [logging.getLogger()] + [
        existing
        for existing in logging.root.manager.loggerDict.values()
        if isinstance(existing, logging.Logger)
    ]:
        level, handlers, propagate = saved.get(id(lg), (logging.NOTSET, [], True))
        lg.setLevel(level)
        lg.handlers[:] = handlers
        lg.propagate = propagate
    loguru.logger.remove()
    loguru.logger.add(sys.stderr, level="DEBUG")
    get_settings.cache_clear()


# --- stand-ins -----------------------------------------------------------------------------------


class _RecordingConversationLog:
    """A conversation log that keeps every record in memory (``ConversationLog`` protocol)."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    @property
    def enabled(self) -> bool:
        return True

    @property
    def dropped(self) -> int:
        return 0

    def write(self, stream: str, record: Mapping[str, Any], *, timestamp_ms: int) -> None:
        self.records.append(dict(record))

    def flush(self, stream: str | None = None, *, timeout_seconds: float | None = None) -> None:
        return None

    def close(self, timeout_seconds: float = 5.0) -> None:
        return None


class _FakeBridge:
    """The brain, unreachable on purpose: only the end-of-call courtesy reaches it."""

    def __init__(self) -> None:
        self.ended: list[str] = []

    async def end_session(self, session_id: str, *, bearer_token: str) -> None:
        self.ended.append(session_id)


@dataclass
class _Stages:
    connection: Any


@dataclass
class _Task:
    """``PipelineTask`` with no vendor behind it: ``cancel`` is how the runner ends it."""

    stages: _Stages
    cancelled: asyncio.Event = field(default_factory=asyncio.Event)

    async def cancel(self) -> None:
        self.cancelled.set()

    async def queue_frame(self, _frame: Any, *_a: Any, **_k: Any) -> None:
        return None


class _Runner:
    """``PipelineRunner`` doing what the transport's input does at start: ``connection.connect()``,
    which is what lets Pipecat raise ``connected`` once the media path is up."""

    def __init__(self, *, name: str, handle_sigint: bool) -> None:
        self.name = name

    async def run(self, task: _Task) -> None:
        await task.stages.connection.connect()
        await task.cancelled.wait()


def _stand_in_for_the_vendor_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _realtime_stages(**kwargs: Any) -> _Stages:
        return _Stages(connection=kwargs["webrtc_connection"])

    monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stages)
    monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda stages: stages)
    monkeypatch.setattr(
        "pipecat.pipeline.task.PipelineTask", lambda pipeline, *_a, **_k: _Task(pipeline)
    )
    monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _Runner)


# --- the call ------------------------------------------------------------------------------------


def _permission(issued_at: float) -> str:
    """A real signed permission naming the caller and the call's lease (``sid``)."""
    claims = {
        "sub": _SUBJECT,
        "act": "brain-bearer-token",
        "sid": _LEASE,
        "iat": issued_at,
        "exp": issued_at + 120.0,
        "aud": VOICE_ARTIFACT_AUDIENCE,
        "iss": VOICE_ARTIFACT_ISSUER,
    }
    return jwt.encode(claims, _SECRET, algorithm="HS256")


def _addresses(sdp: str) -> set[str]:
    """Every network address a session description names (candidates and connection lines)."""
    found: set[str] = set()
    for line in sdp.splitlines():
        parts = line.split()
        if line.startswith("a=candidate:") and len(parts) > 5:
            found.add(parts[4])
        elif line.startswith("c=IN ") and len(parts) > 2:
            found.add(parts[2])
    return {a for a in found if a not in {"0.0.0.0", "::"}}


async def _until(predicate: Any, within: float = 10.0) -> bool:
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.05)
    return predicate()


async def _client_peer() -> RTCPeerConnection:
    # No ICE servers: aiortc's default is a public STUN server, and a unit test stays off the network.
    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    pc.createDataChannel("chat")
    pc.addTransceiver("audio", direction="sendrecv")
    await pc.setLocalDescription(await pc.createOffer())
    return pc


@dataclass
class _Call:
    output: str
    records: list[dict[str, Any]]
    addresses: set[str]
    first_status: int
    first_connected: bool
    restart_status: int
    restart_connected: bool
    ended: bool


def _the_service_as_deployed(monkeypatch: pytest.MonkeyPatch) -> io.StringIO:
    """Settings, logging and pipeline as the voice service runs them, minus every network peer.
    Returns the buffer standing in for the process's stdout/stderr."""
    monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
    monkeypatch.setenv("CONCIERGE_VOICE_STUN_SERVERS", "")
    monkeypatch.setenv("CONCIERGE_LOG_LEVEL", "INFO")
    monkeypatch.setenv("CONCIERGE_VOICE_CAPACITY_RELEASE_URL", "")
    monkeypatch.setenv("CONCIERGE_VOICE_DRAIN_TIMEOUT_SECONDS", "5")
    monkeypatch.delenv("CONCIERGE_CONVERSATION_LOG_GROUP", raising=False)
    get_settings.cache_clear()
    _stand_in_for_the_vendor_pipeline(monkeypatch)
    # Tracing is not logging, and must not reach Langfuse from a unit test.
    monkeypatch.setattr(runner_module, "configure_tracing", lambda: False)

    output = io.StringIO()
    monkeypatch.setattr(sys, "stderr", output)
    monkeypatch.setattr(sys, "stdout", output)
    # basicConfig is a no-op on a root that already has handlers (pytest's); the service starts
    # with none, so its handler — onto `sys.stderr`, i.e. `output` — is installed here as there.
    logging.getLogger().handlers[:] = []

    return output


async def _a_call_that_connects_restarts_and_ends(monkeypatch: pytest.MonkeyPatch) -> _Call:
    """One call through the real service: first offer → media up → a restart offer (Pipecat's own
    wire: the live connection's ``pc_id`` with ``restart_pc``) → media up again → the caller
    leaves (a clean close with no hang-up, which FR-035 says starts the grace window, so the call
    ends by grace expiry, FR-013, no later than FR-048's configured length + 10 s). Returns
    everything the service wrote while it ran."""
    # A short grace window so the call ends inside the wait below; at the 120 s default a correct
    # FR-012 keeps it alive far past it.
    monkeypatch.setenv("CONCIERGE_VOICE_GRACE_WINDOW_SECONDS", "1")
    output = _the_service_as_deployed(monkeypatch)
    app = runner_module.create_app(permission_verifier=HmacPermissionVerifier(_SECRET))
    recording = _RecordingConversationLog()
    addresses: set[str] = set()
    peers: list[RTCPeerConnection] = []
    first_status = restart_status = 0
    first_connected = restart_connected = ended = False

    async with app.router.lifespan_context(app):
        monkeypatch.setattr(conversation_log_module, "_log", recording)
        app.state.brain_bridge = _FakeBridge()
        transport = httpx.ASGITransport(app=app, client=_CALLER_HTTP_ADDRESS)
        async with httpx.AsyncClient(transport=transport, base_url="http://voice.test") as http:
            try:
                first = await _client_peer()
                peers.append(first)
                addresses |= _addresses(first.localDescription.sdp)
                response = await http.post(
                    "/webrtc/offer",
                    json={"sdp": first.localDescription.sdp, "type": "offer"},
                    headers={"X-Voice-Permission": _permission(time.time() - 2.0)},
                )
                first_status = response.status_code
                answer = response.json()
                if first_status == 200:
                    addresses |= _addresses(answer["sdp"])
                    await first.setRemoteDescription(
                        RTCSessionDescription(sdp=answer["sdp"], type="answer")
                    )
                    first_connected = await _until(lambda: first.connectionState == "connected")

                second = await _client_peer()
                peers.append(second)
                addresses |= _addresses(second.localDescription.sdp)
                response = await http.post(
                    "/webrtc/offer",
                    json={
                        "sdp": second.localDescription.sdp,
                        "type": "offer",
                        "pc_id": answer.get("pc_id"),
                        "restart_pc": True,
                    },
                    # A fresh permission for the same caller and lease, as the client fetches one.
                    headers={"X-Voice-Permission": _permission(time.time())},
                )
                restart_status = response.status_code
                if restart_status == 200:
                    restarted = response.json()
                    addresses |= _addresses(restarted["sdp"])
                    await second.setRemoteDescription(
                        RTCSessionDescription(sdp=restarted["sdp"], type="answer")
                    )
                    restart_connected = await _until(lambda: second.connectionState == "connected")
            finally:
                for peer in peers:
                    await peer.close()
            ended = await _until(lambda: not runner_module._SESSION_TASKS, within=20.0)

    return _Call(
        output=output.getvalue(),
        records=recording.records,
        addresses=addresses,
        first_status=first_status,
        first_connected=first_connected,
        restart_status=restart_status,
        restart_connected=restart_connected,
        ended=ended,
    )


def _carries_an_address(line: str, addresses: set[str]) -> bool:
    if any(address in line for address in addresses):
        return True
    if _CALLER_HTTP_ADDRESS[0] in line or _CANDIDATE.search(line):
        return True
    for literal in _IPV4.findall(line):
        try:
            ipaddress.ip_address(literal)
        except ValueError:
            continue
        return True
    return False


# --- tests ---------------------------------------------------------------------------------------


async def test_tc081_no_line_of_a_call_carries_a_caller_network_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-080 (TC-081): a call that connects, restarts and ends writes no IP address and no
    candidate string on any line — ours, Pipecat's (loguru) or aiortc/aioice's (stdlib) — at the
    service's level."""
    call = await _a_call_that_connects_restarts_and_ends(monkeypatch)
    lines = call.output.splitlines()

    leaking = [line for line in lines if _carries_an_address(line, call.addresses)]
    assert not leaking, (
        f"{len(leaking)} log line(s) carry a network address or candidate, e.g. {leaking[:3]}"
    )

    # The call really happened, through both media paths, and ended.
    assert call.addresses, "control: the peers exchanged candidates with addresses"
    assert call.first_status == 200 and call.first_connected
    assert call.restart_status == 200 and call.restart_connected
    assert call.ended, "control: the call ended"
    # Both logging systems were captured at the service's level: a stdlib line of ours and a
    # Pipecat (loguru) line about the restart. Without them a clean capture proves nothing.
    assert any("concierge.transport.runner" in line and "voice offer" in line for line in lines)
    assert any("Reusing existing connection" in line for line in lines)


async def test_tc081b_the_signaling_request_line_carries_no_caller_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-080 (TC-081): the voice app served by uvicorn, as its Dockerfile and host script run it
    (default logging config, proxy headers trusted from loopback), writes no line carrying the
    caller's address when the caller's offer arrives — the HTTP server's access line included. The
    caller sits behind a proxy that names it in ``X-Forwarded-For``, as a caller behind the load
    balancer or the dev subnet router does."""
    import uvicorn

    output = _the_service_as_deployed(monkeypatch)
    app = runner_module.create_app(permission_verifier=HmacPermissionVerifier(_SECRET))
    # uvicorn's dictConfig resolves `ext://sys.stdout`/`sys.stderr` here, onto `output`.
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, lifespan="on"))
    serving = asyncio.create_task(server.serve())
    try:
        assert await _until(lambda: server.started), "control: uvicorn started"
        port = server.servers[0].sockets[0].getsockname()[1]
        async with httpx.AsyncClient() as http:
            response = await http.post(
                f"http://127.0.0.1:{port}/webrtc/offer",
                json={"sdp": "v=0", "type": "offer"},
                headers={"X-Forwarded-For": _CALLER_HTTP_ADDRESS[0]},
            )
    finally:
        server.should_exit = True
        await serving

    # uvicorn's own "running on http://127.0.0.1:<port>" is the server's bind address, not a caller's.
    lines = [line for line in output.getvalue().splitlines() if f"127.0.0.1:{port}" not in line]
    leaking = [line for line in lines if _carries_an_address(line, set())]
    assert not leaking, f"log line(s) carry the caller's address, e.g. {leaking[:3]}"

    # The offer reached the app (refused for its missing permission), and uvicorn's lines were
    # captured at all: without both, a clean capture proves nothing.
    assert response.status_code == 401
    assert "Application startup complete" in output.getvalue()
