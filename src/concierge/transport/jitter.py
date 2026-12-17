"""The caller's audio jitter buffer skips a lost packet instead of waiting for overflow (U1, audit
2026-10-14).

aiortc's receiver (``aiortc/rtcrtpreceiver.py``) builds one
:class:`~aiortc.jitterbuffer.JitterBuffer` per track: capacity 16 with prefetch 4 for audio,
capacity 128 for video. Its ``_remove_frame`` hands a frame on only once it and ``prefetch`` later
frames sit in an UNBROKEN run from the oldest slot. A lost packet breaks the run, so nothing more
comes out until the buffer overflows; ``smart_remove`` then makes room by discarding the oldest
slots — the good packets queued ahead of the gap. For a 20 ms Opus stream that turned each lost
packet into about five (1% uplink loss became 6% of the caller's audio lost, 5% became 25%, 10%
became 44%), and left the buffer 14 packets (280 ms) behind its newest packet instead of 4 (80 ms)
for the rest of the call, because the buffer releases at most one frame per packet it receives and
so never catches up.

:class:`GapSkippingAudioJitterBuffer` keeps aiortc's rule and drops the "unbroken" part: the oldest
buffered frame goes out once ``prefetch`` later frames are buffered, whatever slots between them are
empty. A lost packet's slot is passed over at that moment, so a loss costs exactly the lost packet and
the buffer stays ``prefetch`` packets behind. ``prefetch`` packets is also how long a late packet is
waited for: one reordered on the network by up to 80 ms still plays in its place; one later than
that arrives behind the buffer's origin, and aiortc's own ``add`` drops it. With no loss the output
is the same as aiortc's, frame for frame. A burst of 12 or more lost packets (240 ms) still
overflows into ``smart_remove``, which discards the ``prefetch`` packets queued ahead of it, as
before.

Audio only: video frames span several packets, a gap inside one corrupts it, and the video buffer
asks for a keyframe instead (``pli_flag``). :func:`install` routes only the audio construction to the
new class; the video buffer is aiortc's own class, unchanged.
"""

from __future__ import annotations

from typing import Any

from aiortc import rtcrtpreceiver
from aiortc.jitterbuffer import JitterBuffer, JitterFrame
from aiortc.rtp import RtpPacket

__all__ = ["GapSkippingAudioJitterBuffer", "install"]


class GapSkippingAudioJitterBuffer(JitterBuffer):
    """aiortc's audio jitter buffer, minus the stall on a lost packet (module docstring)."""

    def __init__(self, capacity: int, prefetch: int = 0, is_video: bool = False) -> None:
        super().__init__(capacity, prefetch=prefetch, is_video=False)

    def _remove_frame(self, sequence_number: int) -> JitterFrame | None:
        # `add` calls this after storing a packet, so the origin is set and a slot is filled.
        origin = self._origin
        if origin is None:
            return None
        capacity = self._capacity
        slots = [self._packets[(origin + offset) % capacity] for offset in range(capacity)]

        # The oldest buffered frame: the first filled slot (empty slots before it are lost or late
        # packets) and the unbroken run after it that shares its timestamp.
        start = next((offset for offset, packet in enumerate(slots) if packet is not None), None)
        if start is None:
            return None
        head = slots[start]
        assert head is not None
        packets: list[RtpPacket] = []
        end = start
        while end < capacity:
            packet = slots[end]
            if packet is None or packet.timestamp != head.timestamp:
                break
            packets.append(packet)
            end += 1

        # Later frames buffered behind it, gaps or not. At least one, as in aiortc: the next
        # frame's start is what shows this one is complete.
        later = 0
        timestamp = head.timestamp
        for packet in slots[end:]:
            if packet is not None and packet.timestamp != timestamp:
                later += 1
                timestamp = packet.timestamp
        if later < max(self._prefetch, 1):
            return None

        # Moves the origin past any skipped slots and the frame itself.
        self.remove(end)
        return JitterFrame(
            data=b"".join(packet._data for packet in packets),  # type: ignore[attr-defined]
            timestamp=head.timestamp,
        )


def _jitter_buffer(capacity: int, prefetch: int = 0, is_video: bool = False) -> Any:
    """Stands in for ``JitterBuffer`` inside ``aiortc.rtcrtpreceiver``, same call signature."""
    if is_video:
        return JitterBuffer(capacity, prefetch=prefetch, is_video=True)
    return GapSkippingAudioJitterBuffer(capacity, prefetch=prefetch)


def install() -> None:
    """Make every receiver built from now on use :class:`GapSkippingAudioJitterBuffer` for audio.

    The receiver looks ``JitterBuffer`` up in its own module when it is constructed, so this must
    run before the first peer connection; receivers built earlier keep aiortc's buffer. Idempotent.
    """
    if getattr(rtcrtpreceiver, "JitterBuffer", None) is _jitter_buffer:
        return
    rtcrtpreceiver.JitterBuffer = _jitter_buffer  # type: ignore[attr-defined,assignment]
