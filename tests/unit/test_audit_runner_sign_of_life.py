"""Audit N1 (dev 2026-10-14 03:31:30Z): a short network gap must not throw away the rest of a reply.

Pipecat's ``SmallWebRTCConnection.is_connected()`` answers "a ``ping`` arrived in the last 3 s",
and only a ``ping`` stamps it. Its output transport sends audio only while that holds, and its
output loop does not pace a refused write, so once the client's pings were 3 s late the rest of the
queued reply was drained and discarded in milliseconds, although the peer connection was still up.
A JSON message from the client in that window (a push-to-talk release, a credential refresh) was
queued for a ``connect()`` that never came again.

So, per call: the path is connected while its peer connection says so (the 3 s ping silence stays
the dead-path watcher's signal, T-5, and only moves the grace window's bookkeeping), every message
on the data channel is a sign of life, not only ``ping``, and the end-of-call notice still skips a
path whose sign of life is 3 s old, as it did when ``is_connected()`` said so.

Runs through the real app, its real offer route, Pipecat's real request handler and Pipecat's own
connection class (only its SDP negotiation is stood in for); the harness is T-5's.
"""

from __future__ import annotations

import json
import time
from typing import Any

import pytest
from pipecat.frames.frames import OutputAudioRawFrame
from pipecat.transports.smallwebrtc.transport import SmallWebRTCCallbacks, SmallWebRTCClient

from concierge.config import get_settings

from .test_vcr_t05_dead_path_signs import _LEASE, _Clock, _settle, _VoiceApp

_PTT_RELEASE = {
    "label": "rtvi-ai",
    "type": "client-message",
    "id": "ptt-1",
    "data": {"t": "push_to_talk_stop", "d": {}},
}


@pytest.fixture(autouse=True)
def _clear_settings_cache(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv("CONCIERGE_VOICE_GRACE_WINDOW_SECONDS", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class _AudioTrack:
    def __init__(self) -> None:
        self.written: list[bytes] = []

    async def add_audio_bytes(self, audio: bytes) -> None:
        self.written.append(audio)


async def _noop(*_args: Any) -> None:
    return None


def _output_transport(peer: Any) -> tuple[SmallWebRTCClient, _AudioTrack]:
    """Pipecat's own transport client on ``peer``, with a recording audio track."""
    client = SmallWebRTCClient(
        peer,
        SmallWebRTCCallbacks(
            on_app_message=_noop, on_client_connected=_noop, on_client_disconnected=_noop
        ),
    )
    track = _AudioTrack()
    client._audio_output_track = track  # type: ignore[assignment]
    return client, track


def _reply_chunk() -> OutputAudioRawFrame:
    return OutputAudioRawFrame(audio=b"\x01\x00" * 160, sample_rate=16000, num_channels=1)


async def _client_message(peer: Any, message: dict[str, Any]) -> None:
    """One JSON message from the client on the data channel, as aiortc delivers it."""
    peer._data_channel.emit("message", json.dumps(message))
    await _settle()


def _call_ended_sent(peer: Any) -> list[str]:
    return [m for m in peer._data_channel.sent if "call_ended" in m]


async def test_a_reply_keeps_playing_through_a_ping_gap_while_the_path_is_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N1: the last ping at t=0, none after; at t=3.5 s the peer connection is still connected, so
    the reply's next chunk is written, not refused (a refused write is discarded by Pipecat's
    output loop, with the rest of the reply behind it)."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        clock.mark()
        await peer.ping()
        client, track = _output_transport(peer)

        await clock.quiet_until(3.5)
        assert peer.pc.connectionState == "connected"
        assert peer.is_connected(), "a connected path is not disconnected by a late ping"
        assert await client.write_audio_frame(_reply_chunk()) is True
        assert len(track.written) == 1, "the reply chunk was refused during the ping gap"
    finally:
        await app.aclose()


async def test_a_closed_path_still_refuses_the_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    """N1: the peer connection's own state is the rule, so a path it reports closed takes no
    audio, pinged recently or not."""
    _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        await peer.ping()
        client, track = _output_transport(peer)

        await peer.drop()
        assert not peer.is_connected()
        assert await client.write_audio_frame(_reply_chunk()) is False
        assert track.written == []
    finally:
        await app.aclose()


async def test_a_client_message_in_a_ping_gap_is_delivered_not_queued(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N1: a push-to-talk release arriving 3.5 s after the last ping, on a connected path,
    reaches the call's ``app-message`` handlers now. It is not parked in Pipecat's pending queue,
    which is only flushed by a ``connect()`` that a running call never makes again."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        received: list[Any] = []

        @peer.event_handler("app-message")  # type: ignore[untyped-decorator]
        async def _on_message(_connection: Any, message: Any) -> None:
            received.append(message)

        clock.mark()
        await peer.ping()
        await clock.quiet_until(3.5)
        await _client_message(peer, _PTT_RELEASE)

        assert received == [_PTT_RELEASE]
        assert peer._pending_app_messages == []
    finally:
        await app.aclose()


async def test_any_client_message_is_a_sign_of_life(monkeypatch: pytest.MonkeyPatch) -> None:
    """N1(b): a ping at t=0 and a client message at t=2.5 s, then silence. The message is the last
    sign of life, so the path is declared dead at t=5.5 s, not t=3 s, and the call ends as grace
    window expired 120 s after that."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        clock.mark()
        await peer.ping()

        await clock.quiet_until(2.5)
        await _client_message(peer, _PTT_RELEASE)
        assert peer._last_received_time == pytest.approx(time.time(), abs=0.5)

        await clock.quiet_until(6.0)
        await clock.at(124.0)
        app.assert_live("at t=124 s: the client message at t=2.5 s was not a sign of life")

        await clock.at(126.0)
        await app.assert_ended_by_grace("at t=126 s, 2.5 s + 3 s + 120 s")
    finally:
        await app.aclose()


async def test_a_replaced_path_counts_client_messages_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """N1(b): a restart builds a new peer connection with new listeners; a client message on the
    new path's data channel is still a sign of life."""
    _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        await peer.ping()
        response = await app.post(pc_id=peer.pc_id, restart=True)
        assert response.status_code == 200, response.text
        assert peer.restarts == 1
        await peer.come_up()
        assert peer._last_received_time is None, "Pipecat resets the stamp on a restart"

        await _client_message(peer, _PTT_RELEASE)
        assert peer._last_received_time is not None
    finally:
        await app.aclose()


async def test_the_end_notice_skips_a_path_silent_for_three_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N1(d): ``call_ended`` is not sent on a path whose last sign of life is 3 s old, even in the
    moment before the dead-path watcher has noticed; it is sent once a fresh sign arrives."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        session = app.registry.get_session(_LEASE)
        assert session.tell_client is not None
        clock.mark()
        await peer.ping()

        clock._offset += 3.2  # no await: the watcher gets no turn to declare the path dead
        session.tell_client("drain")
        assert _call_ended_sent(peer) == []

        await peer.ping()
        session.tell_client("drain")
        assert len(_call_ended_sent(peer)) == 1
    finally:
        await app.aclose()
