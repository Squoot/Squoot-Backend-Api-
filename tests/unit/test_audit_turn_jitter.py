"""``jitter.py`` (U1, audit 2026-10-14) — the audio jitter buffer skips a lost packet.

aiortc's receiver builds its audio :class:`~aiortc.jitterbuffer.JitterBuffer` with capacity 16 and
prefetch 4. Left alone, one lost packet stalls its output until the buffer overflows; the overflow
then discards the good packets queued ahead of the gap, and the buffer runs ~280 ms behind instead
of ~80 ms for the rest of the call. Measured with the auditor's simulation: 1% uplink loss became 6%
of the caller's audio lost, 5% became 25%, 10% became 44%.

These drive the REAL aiortc buffer API (``add`` with synthetic RTP packets), built exactly the way
``RTCRtpReceiver`` builds it, after :func:`concierge.transport.jitter.install`.
"""

from __future__ import annotations

import random
from typing import Any

import pytest
from aiortc import rtcrtpreceiver
from aiortc.jitterbuffer import JitterBuffer
from aiortc.rtp import RtpPacket

from concierge.transport import jitter

_CAPACITY = 16
_PREFETCH = 4
"""What ``RTCRtpReceiver`` builds its audio buffer with (aiortc 1.15)."""

_SAMPLES_PER_PACKET = 960  # 20 ms of 48 kHz Opus


@pytest.fixture(autouse=True)
def _installed(monkeypatch: pytest.MonkeyPatch) -> None:
    # Whatever install() does to the receiver module is undone after each test.
    monkeypatch.setattr(rtcrtpreceiver, "JitterBuffer", rtcrtpreceiver.JitterBuffer)
    jitter.install()


def _audio_buffer() -> Any:
    return rtcrtpreceiver.JitterBuffer(capacity=_CAPACITY, prefetch=_PREFETCH)


def _packet(index: int) -> RtpPacket:
    packet = RtpPacket(
        payload_type=111,
        sequence_number=index % 65536,
        timestamp=(index * _SAMPLES_PER_PACKET) % 2**32,
    )
    # What the receiver sets after depayloading; carries the index so we can see what came out.
    packet._data = index.to_bytes(8, "big")  # type: ignore[attr-defined]
    return packet


def _feed(buffer: Any, order: list[int]) -> list[tuple[int, int]]:
    """Add packets in ``order``; return ``(arrived, emitted)`` index pairs, one per emitted frame."""
    out: list[tuple[int, int]] = []
    for index in order:
        _pli, frame = buffer.add(_packet(index))
        if frame is not None:
            out.append((index, int.from_bytes(frame.data, "big")))
    return out


def _lag_after(buffer: Any, order: list[int], checkpoints: set[int]) -> dict[int, int]:
    """Packets between the newest arrived and the newest emitted, at each checkpoint arrival."""
    newest_emitted = -1
    lag: dict[int, int] = {}
    for index in order:
        _pli, frame = buffer.add(_packet(index))
        if frame is not None:
            newest_emitted = int.from_bytes(frame.data, "big")
        if index in checkpoints:
            lag[index] = index - newest_emitted
    return lag


@pytest.mark.parametrize("loss", [0.01, 0.05, 0.10])
def test_random_uplink_loss_loses_only_the_lost_packets(loss: float) -> None:
    """The auditor's measurement: 1% → 6%, 5% → 25%, 10% → 44% of the caller's audio lost.

    Every packet that ARRIVES must come out, in order, except the last few still held at the end."""
    rng = random.Random(1)
    arrived = [i for i in range(5000) if rng.random() >= loss]

    emitted = [e for _a, e in _feed(_audio_buffer(), arrived)]

    assert len(arrived) - len(emitted) <= _PREFETCH, (
        f"{loss:.0%} uplink loss: {len(arrived)} packets arrived, only {len(emitted)} came out"
    )
    assert emitted == arrived[: len(emitted)]


def test_the_buffer_lag_returns_to_prefetch_after_a_lost_packet() -> None:
    """One lost packet used to leave the buffer 14 packets (280 ms) behind for the rest of the call."""
    order = [i for i in range(1000) if i != 100]

    lag = _lag_after(_audio_buffer(), order, {50, 99, 120, 500, 999})

    assert lag == {50: _PREFETCH, 99: _PREFETCH, 120: _PREFETCH, 500: _PREFETCH, 999: _PREFETCH}


def test_a_burst_loss_inside_the_buffer_loses_only_the_burst() -> None:
    lost = set(range(100, 108))
    order = [i for i in range(400) if i not in lost]

    emitted = [e for _a, e in _feed(_audio_buffer(), order)]

    assert emitted == order[: len(emitted)]
    assert len(order) - len(emitted) == _PREFETCH
    assert _lag_after(_audio_buffer(), order, {399}) == {399: _PREFETCH}


def test_a_packet_reordered_within_prefetch_is_waited_for() -> None:
    """Skipping must not start before ``prefetch`` later packets are in: a packet that is merely
    late (reordered on the network) still plays, in its place."""
    order = list(range(100)) + [101, 102, 100] + list(range(103, 200))

    emitted = [e for _a, e in _feed(_audio_buffer(), order)]

    assert emitted == list(range(len(emitted)))
    assert len(emitted) == 200 - _PREFETCH


def test_a_packet_later_than_prefetch_is_dropped_not_played_out_of_order() -> None:
    order = list(range(100)) + list(range(101, 108)) + [100] + list(range(108, 200))

    emitted = [e for _a, e in _feed(_audio_buffer(), order)]

    assert 100 not in emitted
    assert emitted == sorted(emitted)
    assert emitted == [i for i in range(200) if i != 100][: len(emitted)]


def test_sequence_number_wraparound_keeps_the_fix() -> None:
    start = 65536 - 50
    order = [i for i in range(start, start + 300) if i != 65536 + 3]

    emitted = [e for _a, e in _feed(_audio_buffer(), order)]

    assert emitted == order[: len(emitted)]
    assert len(order) - len(emitted) == _PREFETCH


def test_the_video_buffer_is_untouched() -> None:
    video = rtcrtpreceiver.JitterBuffer(capacity=128, is_video=True)

    assert type(video) is JitterBuffer


def test_install_is_idempotent() -> None:
    patched = rtcrtpreceiver.JitterBuffer

    jitter.install()
    jitter.install()

    assert rtcrtpreceiver.JitterBuffer is patched
    order = [i for i in range(300) if i != 100]
    assert _lag_after(_audio_buffer(), order, {299}) == {299: _PREFETCH}


class _OpenTransport:
    state = "new"


def test_the_receiver_builds_the_patched_audio_buffer_and_the_original_video_one() -> None:
    """End to end through aiortc's own construction, which is what a peer connection does."""
    audio = rtcrtpreceiver.RTCRtpReceiver("audio", _OpenTransport())  # type: ignore[arg-type]
    video = rtcrtpreceiver.RTCRtpReceiver("video", _OpenTransport())  # type: ignore[arg-type]
    audio_buffer = audio._RTCRtpReceiver__jitter_buffer  # type: ignore[attr-defined]
    video_buffer = video._RTCRtpReceiver__jitter_buffer  # type: ignore[attr-defined]

    order = [i for i in range(300) if i != 100]
    assert _lag_after(audio_buffer, order, {299}) == {299: _PREFETCH}
    assert type(video_buffer) is JitterBuffer
