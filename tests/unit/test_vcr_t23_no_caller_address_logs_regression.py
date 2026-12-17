"""voice-connection-resilience T-23, regression guard — no application line about a connection
carries a network address or the caller's subject (FR-064). Holds today; kept so it keeps holding.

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
    leaves. Returns everything the service wrote while it ran."""
    # T-4 (#188): a closed path with no hang-up keeps the call alive for its grace window (FR-012,
    # FR-035), and it ends by that window expiring (FR-013). A 1 s window lets the call end inside
    # the wait below; at the 120 s default it would (correctly) outlive it.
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
            ended = await _until(lambda: not runner_module._SESSION_TASKS, within=10.0)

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


async def test_tc081a_no_connection_line_carries_the_subject_or_an_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-064 (TC-081): the service's own lines about the call's connection events carry neither a
    network address nor the caller's subject — while the conversation-log record keeps its user id
    (out of scope to remove), which proves the subject was there to leak."""
    call = await _a_call_that_connects_restarts_and_ends(monkeypatch)
    ours = [line for line in call.output.splitlines() if ":concierge." in line]

    assert not [line for line in ours if _SUBJECT in line], "an application line names the subject"
    leaking = [line for line in ours if _carries_an_address(line, call.addresses)]
    assert not leaking, f"application line(s) carry a network address, e.g. {leaking[:3]}"

    assert any(record.get("user_id") == _SUBJECT for record in call.records), (
        "the conversation-log record must keep its user id"
    )
    assert any("voice offer" in line for line in ours), "control: connection lines were captured"
    assert call.first_connected and call.ended
