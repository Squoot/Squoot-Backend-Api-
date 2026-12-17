"""Restart negotiation, one at a time per call (voice-connection-resilience T-7, #191).

FR-049, FR-050, FR-051, FR-052, FR-070, EC-002, EC-020, through the voice app's real offer
endpoint, Pipecat's real ``SmallWebRTCRequestHandler``, the real ``_run_voice_session`` and real
``Settings``. Only the peer connection and the pipeline under it are doubles.

The peer double behaves like Pipecat 1.12's ``SmallWebRTCConnection``: ``renegotiate(restart_pc=
True)`` fires ``disconnected``, closes the current media path and mints a NEW connection
identifier before it ever parses the offer (``connection.py:453-462``), then parses it the way
aiortc's ``setRemoteDescription`` does and answers. So an unparseable offer that reaches it has
already closed the live path, exactly as in production.

Restart offers go out on the agreed wire: body ``{sdp, type, pc_id, restart_pc: true}``, with a
fresh permission (its own ``jti``) naming the call's subject and session id. Refusals are asserted
as the exact ``{"detail": "<code>"}`` body the contract table names.
"""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from aiortc import sdp as aiortc_sdp
from fastapi import FastAPI

from concierge.config import get_settings
from concierge.transport.capacity import HeartbeatOutcome, SessionEndReport
from concierge.transport.runner import create_app
from concierge.transport.session import VoiceSessionRegistry

from ._helpers import mint_test_artifact, permission_verifier_for_tests

# Real-shaped ids: squoot_be's subjects and lease ids are UUIDs, and Pipecat's connection ids are
# "SmallWebRTCConnection#<n>-<uuid hex>".
SUBJECT = "3f6c1d2e-8a4b-4c71-9e02-5b7d9a1c4e88"
SID = "b81e5a07-2c3d-4f9a-8e61-0d4c7b2a9f13"
OTHER_SID = "e4a29c1b-7d05-4b8e-a3f6-91c0d2e5b7a4"


def _offer_sdp(tag: int) -> str:
    """A client offer shaped like the iOS SDK's (audio plus the data channel). ``tag`` is the
    ``o=`` session id, which tells the offers in one test apart."""
    media_tail = (
        "c=IN IP4 0.0.0.0\r\n"
        "a=ice-ufrag:A1b2\r\n"
        "a=ice-pwd:Zz9Yy8Xx7Ww6Vv5Uu4Tt3Ss2\r\n"
        "a=ice-options:trickle\r\n"
        "a=fingerprint:sha-256 0A:1B:2C:3D:4E:5F:60:71:82:93:A4:B5:C6:D7:E8:F9:"
        "0A:1B:2C:3D:4E:5F:60:71:82:93:A4:B5:C6:D7:E8:F9\r\n"
        "a=setup:actpass\r\n"
    )
    return (
        "v=0\r\n"
        f"o=- {tag} 2 IN IP4 127.0.0.1\r\n"
        "s=-\r\n"
        "t=0 0\r\n"
        "a=group:BUNDLE 0 1\r\n"
        "a=msid-semantic: WMS\r\n"
        "m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n"
        f"{media_tail}"
        "a=rtcp:9 IN IP4 0.0.0.0\r\n"
        "a=mid:0\r\n"
        "a=sendrecv\r\n"
        "a=rtcp-mux\r\n"
        "a=rtpmap:111 opus/48000/2\r\n"
        "m=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\n"
        f"{media_tail}"
        "a=mid:1\r\n"
        "a=sctp-port:5000\r\n"
        "a=max-message-size:262144\r\n"
    )


def _unparseable_sdp(tag: int) -> str:
    """The same offer with a version line aiortc's parser rejects (``int("zero")`` raises
    ``ValueError``). aiortc accepts most garbage as an empty description, so this one is chosen
    because it genuinely fails to parse."""
    return _offer_sdp(tag).replace("v=0\r\n", "v=zero\r\n", 1)


def _tag(sdp: str) -> int:
    match = re.search(r"^o=- (\d+) ", sdp, re.MULTILINE)
    return int(match.group(1)) if match else -1


_ANSWER_SDP = (
    "v=0\r\n"
    "o=- 3969338409 3969338409 IN IP4 0.0.0.0\r\n"
    "s=-\r\n"
    "t=0 0\r\n"
    "a=group:BUNDLE 0 1\r\n"
    "m=audio 47213 UDP/TLS/RTP/SAVPF 111\r\n"
    "c=IN IP4 10.10.28.159\r\n"
    "a=mid:0\r\n"
    "a=candidate:1 1 udp 2130706431 10.10.28.159 47213 typ host\r\n"
    "a=end-of-candidates\r\n"
)


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Any:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@asynccontextmanager
async def _noop_lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield


async def _realtime_stand_in(**_kwargs: Any) -> Any:
    """``realtime_stages`` with no vendor behind it: these tests prove the runner's wiring."""
    return object()


async def _until(predicate: Callable[[], bool], *, seconds: float = 3.0) -> None:
    for _ in range(int(seconds / 0.005)):
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition never held")


class _Reporter:
    """Capacity reporter double: records every end report; every heartbeat renews."""

    def __init__(self) -> None:
        self.reports: list[SessionEndReport] = []

    async def report_ended(self, report: SessionEndReport) -> None:
        self.reports.append(report)

    async def report_heartbeat(self, session_id: str) -> HeartbeatOutcome:
        return HeartbeatOutcome.RENEWED


class _Task:
    """A pipeline task double whose ``cancel`` releases a runner waiting on it, like a real one."""

    def __init__(self) -> None:
        self.cancelled = False
        self.cancelled_event = asyncio.Event()

    async def cancel(self) -> None:
        self.cancelled = True
        self.cancelled_event.set()

    async def queue_frame(self, frame: Any) -> None:
        return None


class _Clock:
    """Real ``time.monotonic`` plus an offset the test advances. The event loop's own clock reads
    ``time.monotonic`` too, so its timers follow. Installed before the app is built."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.offset = 0.0
        real = time.monotonic
        monkeypatch.setattr(time, "monotonic", lambda: real() + self.offset)

    def advance(self, seconds: float) -> None:
        self.offset += seconds


class _Peer:
    """A ``SmallWebRTCConnection`` double the REAL ``SmallWebRTCRequestHandler`` builds, answers
    and reuses. It keeps every negotiation it ran, in order, and how many ran at once."""

    _built = 0

    def __init__(self, harness: _Call) -> None:
        type(self)._built += 1
        self._name = f"SmallWebRTCConnection#{type(self)._built}"
        self._harness = harness
        self.pc_id = self._mint()
        self.ids = [self.pc_id]
        self._handlers: dict[str, list[Callable[..., Awaitable[Any]]]] = {}
        self._connected = False
        self._data_channel = SimpleNamespace(readyState="connecting")
        self._answer: dict[str, str] | None = None
        self.disconnect = AsyncMock(side_effect=self._disconnect)
        self.renegotiated: list[int] = []
        self.negotiations: list[tuple[str, int]] = []
        self.closed_paths: list[str] = []
        self.disconnected_events = 0
        self._active = 0
        self.max_active = 0
        self.app_messages: list[Any] = []

    def _mint(self) -> str:
        return f"{self._name}-{uuid.uuid4().hex}"

    def event_handler(self, name: str) -> Any:
        def _register(fn: Any) -> Any:
            self.add_event_handler(name, fn)
            return fn

        return _register

    def add_event_handler(self, name: str, fn: Callable[..., Awaitable[Any]]) -> None:
        self._handlers.setdefault(name, []).append(fn)

    async def _fire(self, name: str) -> None:
        for handler in list(self._handlers.get(name, [])):
            await handler(self)

    def is_connected(self) -> bool:
        return self._connected

    def send_app_message(self, message: Any) -> None:
        self.app_messages.append(message)

    async def initialize(self, *, sdp: str, type: str) -> None:
        aiortc_sdp.SessionDescription.parse(sdp)
        self._answer = {"sdp": _ANSWER_SDP, "type": "answer", "pc_id": self.pc_id}

    async def renegotiate(self, *, sdp: str, type: str, restart_pc: bool = False) -> None:
        tag = _tag(sdp)
        self.renegotiated.append(tag)
        if restart_pc:
            # Pipecat closes the current path and builds a new one BEFORE it parses the offer.
            self.disconnected_events += 1
            await self._fire("disconnected")
            self.closed_paths.append(self.pc_id)
            self._connected = False
            self._data_channel = SimpleNamespace(readyState="closed")
            self.pc_id = self._mint()
            self.ids.append(self.pc_id)
            self._answer = None
        self._active += 1
        self.max_active = max(self.max_active, self._active)
        self.negotiations.append(("start", tag))
        try:
            aiortc_sdp.SessionDescription.parse(sdp)  # what setRemoteDescription runs first
            gate = self._harness.holds.get(tag)
            if gate is not None:
                await gate.wait()
            if tag in self._harness.failing:
                raise ConnectionError("ICE gathering failed while answering the restart offer")
            self._answer = {"sdp": _ANSWER_SDP, "type": "answer", "pc_id": self.pc_id}
        finally:
            self._active -= 1
            self.negotiations.append(("end", tag))

    def get_answer(self) -> dict[str, str] | None:
        return dict(self._answer) if self._answer else None

    async def restore(self) -> None:
        """The media path connects with its data channel open."""
        self._connected = True
        self._data_channel = SimpleNamespace(readyState="open")
        await self._fire("connected")

    async def _disconnect(self) -> None:
        self.closed_paths.append(self.pc_id)
        self._connected = False
        await self._fire("closed")


class _Call:
    """The voice app through its real offer endpoint with one live, connected call on it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import concierge.transport.runner as runner_module

        self.peers: list[_Peer] = []
        self.tasks: list[_Task] = []
        self.ran: list[_Task] = []
        self.holds: dict[int, asyncio.Event] = {}
        self.failing: set[int] = set()
        self.reporter = _Reporter()
        self._runner_module = runner_module
        self._sessions_before = set(runner_module._SESSION_TASKS)
        harness = self

        def _peer(**_kwargs: Any) -> _Peer:
            peer = _Peer(harness)
            harness.peers.append(peer)
            return peer

        def _task(*_args: Any, **_kwargs: Any) -> _Task:
            task = _Task()
            harness.tasks.append(task)
            return task

        class _Runner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, task: Any) -> None:
                harness.ran.append(task)
                await task.cancelled_event.wait()

        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
        monkeypatch.setattr(
            "pipecat.transports.smallwebrtc.request_handler.SmallWebRTCConnection", _peer
        )
        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stand_in)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", _task)
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _Runner)
        self.app = create_app(
            lifespan_=_noop_lifespan,
            permission_verifier=permission_verifier_for_tests(),
            capacity_reporter=self.reporter,
        )
        self.registry: VoiceSessionRegistry = self.app.state.voice_sessions
        # A negotiation that raises inside the app must come back as the response the caller
        # gets, not as an exception in the test.
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app, raise_app_exceptions=False),
            base_url="http://voice.test",
        )
        self.original_pc_id = ""

    @property
    def peer(self) -> _Peer:
        assert len(self.peers) == 1, "a restart must never build a second connection"
        return self.peers[0]

    @staticmethod
    def permission(*, sid: str = SID, jti: str | None = None) -> dict[str, str]:
        return {
            "X-Voice-Permission": mint_test_artifact(
                subject=SUBJECT, sid=sid, jti=jti or uuid.uuid4().hex
            )
        }

    async def dial(self) -> str:
        """Open the call and connect its media path, as a caller's first offer does."""
        response = await self.client.post(
            "/webrtc/offer",
            json={"sdp": _offer_sdp(1), "type": "offer"},
            headers=self.permission(),
        )
        assert response.status_code == 200, response.text
        await _until(lambda: len(self.ran) == 1)
        await self.peers[0].restore()
        self.original_pc_id = str(response.json()["pc_id"])
        return self.original_pc_id

    async def restart(
        self,
        *,
        pc_id: str,
        sdp: str,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        return await self.client.post(
            "/webrtc/offer",
            json={"sdp": sdp, "type": "offer", "pc_id": pc_id, "restart_pc": True},
            headers=headers or self.permission(),
        )

    def send(self, *, pc_id: str, sdp: str, headers: dict[str, str] | None = None) -> Any:
        return asyncio.create_task(self.restart(pc_id=pc_id, sdp=sdp, headers=headers))

    def hold(self, tag: int) -> asyncio.Event:
        gate = asyncio.Event()
        self.holds[tag] = gate
        return gate

    def assert_call_live(self) -> None:
        assert self.registry.active_session_ids() == [SID]
        assert self.reporter.reports == []
        assert not self.tasks[0].cancelled

    async def aclose(self) -> None:
        for gate in self.holds.values():
            gate.set()
        for task in self.tasks:  # the caller hangs up
            task.cancelled_event.set()
        ours = self._runner_module._SESSION_TASKS - self._sessions_before
        await asyncio.wait_for(asyncio.gather(*ours, return_exceptions=True), timeout=5.0)
        await self.client.aclose()


def _body(response: httpx.Response) -> Any:
    """The response body as JSON, or its raw text when it is not JSON (a bare 500), so a wrong
    body fails as an assertion rather than as a decode error."""
    try:
        return response.json()
    except ValueError:
        return response.text


async def _settle(*pending: Any) -> list[httpx.Response]:
    return list(await asyncio.wait_for(asyncio.gather(*pending), timeout=5.0))


# --- FR-049 (TC-066): an unparseable session description never closes the live path ----------


async def test_tc066a_unparseable_restart_offer_is_refused_and_the_live_path_stays_connected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-049 (TC-066): an authorized restart offer whose SDP cannot be parsed is refused 400
    ``bad_offer`` before Pipecat ever renegotiates — so the current path is never closed."""
    call = _Call(monkeypatch)
    try:
        pc_id = await call.dial()

        response = await call.restart(pc_id=pc_id, sdp=_unparseable_sdp(2))

        assert response.status_code == 400, response.text
        assert _body(response) == {"detail": "bad_offer"}
        peer = call.peer
        assert peer.renegotiated == [], "the offer must be parsed before Pipecat renegotiates"
        assert peer.disconnected_events == 0
        assert peer.closed_paths == []
        peer.disconnect.assert_not_awaited()
        assert peer.pc_id == pc_id
        assert peer.is_connected()
        call.assert_call_live()
    finally:
        await call.aclose()


async def test_tc066b_unparseable_restart_offer_starts_no_grace_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-049 (TC-066): a refused unparseable restart offer is no media-down moment, so no grace
    window runs from it: well past the longest possible window the call is still live."""
    clock = _Clock(monkeypatch)
    call = _Call(monkeypatch)
    try:
        pc_id = await call.dial()

        response = await call.restart(pc_id=pc_id, sdp=_unparseable_sdp(2))
        assert response.status_code == 400, response.text
        assert _body(response) == {"detail": "bad_offer"}

        clock.advance(120.0 + 10.0 + 60.0)
        await asyncio.sleep(0.2)

        call.assert_call_live()
        assert call.peer.is_connected()
    finally:
        await call.aclose()


# --- FR-050 / EC-020 (TC-067): a failed negotiation is a server failure; the call waits -------


async def test_tc067a_failed_restart_negotiation_is_refused_500_and_a_later_restart_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-050 (TC-067), EC-020: an authorized restart offer whose negotiation raises is refused
    500 ``restart_failed``; the call stays live and the caller's next restart offer is answered
    on the same call."""
    call = _Call(monkeypatch)
    try:
        pc_id = await call.dial()
        call.failing.add(2)

        failed = await call.restart(pc_id=pc_id, sdp=_offer_sdp(2))

        assert failed.status_code == 500, failed.text
        assert _body(failed) == {"detail": "restart_failed"}
        assert call.peer.renegotiated == [2], "the negotiation must actually have run and failed"
        call.assert_call_live()

        # The client got no new connection identifier, so it names the one it holds.
        retried = await call.restart(pc_id=pc_id, sdp=_offer_sdp(3))

        assert retried.status_code == 200, retried.text
        assert retried.json()["pc_id"] == call.peer.pc_id
        assert retried.json()["pc_id"] != pc_id
        assert call.peer.renegotiated == [2, 3]
        call.assert_call_live()
        assert len(call.ran) == 1
    finally:
        await call.aclose()


async def test_tc067b_failed_restart_keeps_the_grace_window_running_from_the_offers_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-020 (TC-067), FR-050: after a refused ``restart_failed`` the call stays down from the
    offer's receipt: live just before receipt + 120 s (the default window), ended as
    ``grace_expired`` just after it."""
    clock = _Clock(monkeypatch)
    call = _Call(monkeypatch)
    try:
        pc_id = await call.dial()
        call.failing.add(2)
        clock.advance(20.0)  # the path was up for a while before the restart offer arrived

        failed = await call.restart(pc_id=pc_id, sdp=_offer_sdp(2))
        assert failed.status_code == 500, failed.text
        assert _body(failed) == {"detail": "restart_failed"}

        clock.advance(120.0 - 0.5)
        await asyncio.sleep(0.2)
        call.assert_call_live()

        clock.advance(1.0)
        await _until(lambda: bool(call.reporter.reports))

        assert call.registry.active_session_ids() == []
        assert len(call.reporter.reports) == 1
        assert call.reporter.reports[0].session_id == SID
        assert str(call.reporter.reports[0].reason) == "grace_expired"
    finally:
        await call.aclose()


# --- FR-051 (TC-068): one restart negotiation per call at a time -------------------------------


async def test_tc068_a_second_restart_negotiates_only_after_the_first_settles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-051 (TC-068): restart offers A and B for one call, A's negotiation held open: B's
    negotiation starts only once A's has settled; never two at once."""
    call = _Call(monkeypatch)
    try:
        pc_id = await call.dial()
        release_a = call.hold(2)

        a = call.send(pc_id=pc_id, sdp=_offer_sdp(2))
        await _until(lambda: call.peer.renegotiated == [2])
        b = call.send(pc_id=pc_id, sdp=_offer_sdp(3))
        await asyncio.sleep(0.2)

        assert call.peer.renegotiated == [2], "B must not negotiate while A's negotiation runs"

        release_a.set()
        answer_a, answer_b = await _settle(a, b)

        assert answer_a.status_code == 200, answer_a.text
        assert answer_b.status_code == 200, answer_b.text
        assert call.peer.negotiations == [("start", 2), ("end", 2), ("start", 3), ("end", 3)]
        assert call.peer.max_active == 1
        call.assert_call_live()
    finally:
        await call.aclose()


# --- FR-052 (TC-069): a newer valid offer supersedes a waiting one; a refused one does not -----


async def test_tc069a_a_newer_valid_restart_supersedes_the_waiting_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-052 (TC-069): A waits behind a negotiation in progress; a newer valid B for the same
    call refuses A 409 ``restart_superseded``, and B is answered. A never negotiates."""
    call = _Call(monkeypatch)
    try:
        pc_id = await call.dial()
        release_x = call.hold(2)

        x = call.send(pc_id=pc_id, sdp=_offer_sdp(2))
        await _until(lambda: call.peer.renegotiated == [2])
        a = call.send(pc_id=pc_id, sdp=_offer_sdp(3))
        await asyncio.sleep(0.1)
        b = call.send(pc_id=pc_id, sdp=_offer_sdp(4))
        await asyncio.sleep(0.1)

        release_x.set()
        answer_x, answer_a, answer_b = await _settle(x, a, b)

        assert answer_a.status_code == 409, answer_a.text
        assert _body(answer_a) == {"detail": "restart_superseded"}
        assert answer_x.status_code == 200, answer_x.text
        assert answer_b.status_code == 200, answer_b.text
        assert call.peer.renegotiated == [2, 4], "a superseded offer must never negotiate"
        assert call.peer.max_active == 1
        call.assert_call_live()
    finally:
        await call.aclose()


async def test_tc069b_a_newer_restart_refused_403_supersedes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-052 (TC-069): a newer B that fails the identity checks (its permission names another
    session id) is refused 403 ``restart_not_permitted`` and supersedes nothing: the waiting A
    is negotiated and answered."""
    call = _Call(monkeypatch)
    try:
        pc_id = await call.dial()
        release_x = call.hold(2)

        x = call.send(pc_id=pc_id, sdp=_offer_sdp(2))
        await _until(lambda: call.peer.renegotiated == [2])
        a = call.send(pc_id=pc_id, sdp=_offer_sdp(3))
        await asyncio.sleep(0.1)
        b = call.send(pc_id=pc_id, sdp=_offer_sdp(4), headers=call.permission(sid=OTHER_SID))
        await asyncio.sleep(0.1)

        release_x.set()
        answer_x, answer_a, answer_b = await _settle(x, a, b)

        assert answer_b.status_code == 403, answer_b.text
        assert _body(answer_b) == {"detail": "restart_not_permitted"}
        assert answer_x.status_code == 200, answer_x.text
        assert answer_a.status_code == 200, answer_a.text
        assert call.peer.renegotiated == [2, 3]
        assert call.peer.max_active == 1
        call.assert_call_live()
    finally:
        await call.aclose()


async def test_tc069c_a_newer_restart_with_an_unparseable_sdp_supersedes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-052 (TC-069): a newer B whose session description cannot be parsed is refused 400
    ``bad_offer`` and supersedes nothing: the waiting A is negotiated and answered."""
    call = _Call(monkeypatch)
    try:
        pc_id = await call.dial()
        release_x = call.hold(2)

        x = call.send(pc_id=pc_id, sdp=_offer_sdp(2))
        await _until(lambda: call.peer.renegotiated == [2])
        a = call.send(pc_id=pc_id, sdp=_offer_sdp(3))
        await asyncio.sleep(0.1)
        b = call.send(pc_id=pc_id, sdp=_unparseable_sdp(4))
        await asyncio.sleep(0.1)

        release_x.set()
        answer_x, answer_a, answer_b = await _settle(x, a, b)

        assert answer_b.status_code == 400, answer_b.text
        assert _body(answer_b) == {"detail": "bad_offer"}
        assert answer_x.status_code == 200, answer_x.text
        assert answer_a.status_code == 200, answer_a.text
        assert call.peer.renegotiated == [2, 3]
        assert call.peer.max_active == 1
        call.assert_call_live()
    finally:
        await call.aclose()


# --- FR-070 (TC-092): a superseded offer counts nothing ----------------------------------------


async def test_tc092_a_superseded_restart_counts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-070 (TC-092): A superseded by B; once B is answered, A's own permission presented again
    in a new restart offer is accepted (A's was never counted as accepted), B raised the restart
    count by exactly one, and no connection identifier was ever minted for A."""
    call = _Call(monkeypatch)
    try:
        pc_id = await call.dial()
        release_x = call.hold(2)
        permission_a = call.permission()

        x = call.send(pc_id=pc_id, sdp=_offer_sdp(2))
        await _until(lambda: call.peer.renegotiated == [2])
        a = call.send(pc_id=pc_id, sdp=_offer_sdp(3), headers=permission_a)
        await asyncio.sleep(0.1)
        b = call.send(pc_id=pc_id, sdp=_offer_sdp(4))
        await asyncio.sleep(0.1)

        release_x.set()
        answer_x, answer_a, answer_b = await _settle(x, a, b)

        assert answer_a.status_code == 409, answer_a.text
        assert _body(answer_a) == {"detail": "restart_superseded"}, "no id may be minted for A"
        assert answer_x.status_code == 200, answer_x.text
        assert answer_b.status_code == 200, answer_b.text
        assert call.peer.renegotiated == [2, 4], "B counts once; A counts nothing"
        minted_before_c = list(call.peer.ids)
        assert minted_before_c == [
            pc_id,
            answer_x.json()["pc_id"],
            answer_b.json()["pc_id"],
        ]

        again = await call.restart(
            pc_id=str(answer_b.json()["pc_id"]), sdp=_offer_sdp(5), headers=permission_a
        )

        assert again.status_code == 200, again.text
        assert call.peer.renegotiated == [2, 4, 5]
        assert call.peer.ids == [*minted_before_c, again.json()["pc_id"]]
        call.assert_call_live()
    finally:
        await call.aclose()


# --- EC-002 (TC-039): three restart offers inside a second ------------------------------------


async def test_tc039_double_restart_negotiates_one_at_a_time_on_one_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-002 (TC-039): restart offers A, B, C for one call within 1 s, A's negotiation held open
    while B and C arrive: A answered, B refused 409 ``restart_superseded``, C negotiated after A
    and answered on the same call; never two negotiations at once; the live-call count stays one."""
    call = _Call(monkeypatch)
    try:
        pc_id = await call.dial()
        release_a = call.hold(2)

        first_sent = time.monotonic()
        a = call.send(pc_id=pc_id, sdp=_offer_sdp(2))
        await _until(lambda: call.peer.renegotiated == [2])
        b = call.send(pc_id=pc_id, sdp=_offer_sdp(3))
        await asyncio.sleep(0.05)
        c = call.send(pc_id=pc_id, sdp=_offer_sdp(4))
        assert time.monotonic() - first_sent < 1.0
        await asyncio.sleep(0.1)

        release_a.set()
        answer_a, answer_b, answer_c = await _settle(a, b, c)

        assert answer_b.status_code == 409, answer_b.text
        assert _body(answer_b) == {"detail": "restart_superseded"}
        assert answer_a.status_code == 200, answer_a.text
        assert answer_c.status_code == 200, answer_c.text
        assert call.peer.negotiations == [("start", 2), ("end", 2), ("start", 4), ("end", 4)]
        assert call.peer.max_active == 1
        assert answer_c.json()["pc_id"] == call.peer.pc_id
        assert answer_c.json()["pc_id"] != answer_a.json()["pc_id"]
        assert len(call.ran) == 1, "C is answered on the same call, not a new one"
        assert call.registry.active_session_count() == 1
        call.assert_call_live()
    finally:
        await call.aclose()
