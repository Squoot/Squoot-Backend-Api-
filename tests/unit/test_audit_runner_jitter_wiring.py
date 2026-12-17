"""Audit U1 wiring: importing the voice runner installs the gap-skipping audio jitter buffer.

aiortc's receiver looks ``JitterBuffer`` up in its own module when it is built, so the buffer has to
be installed before the first peer connection. The runner module is what the voice service's
process imports (``concierge.transport.runner:app``), so importing it is what installs the buffer:
a new audio ``RTCRtpReceiver`` gets :class:`GapSkippingAudioJitterBuffer`, a new video one keeps
aiortc's own ``JitterBuffer``.

Checked in a fresh interpreter: this test process has long since imported the runner, so only a new
one shows that the import itself does it.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import concierge

_PROBE = textwrap.dedent(
    """
    from aiortc import rtcrtpreceiver
    from aiortc.jitterbuffer import JitterBuffer

    original = rtcrtpreceiver.JitterBuffer
    assert original is JitterBuffer, "something installed a buffer before the runner was imported"

    import concierge.transport.runner  # noqa: F401
    from concierge.transport.jitter import GapSkippingAudioJitterBuffer


    class _Transport:
        state = "new"


    def _buffer(kind):
        receiver = rtcrtpreceiver.RTCRtpReceiver(kind, _Transport())
        return receiver._RTCRtpReceiver__jitter_buffer


    audio, video = _buffer("audio"), _buffer("video")
    print("audio", type(audio).__name__, audio._capacity, audio._prefetch)
    print("video", type(video).__name__, type(video) is JitterBuffer, video._is_video)
    """
)


def test_importing_the_runner_gives_new_audio_receivers_the_gap_skipping_buffer(
    tmp_path: Path,
) -> None:
    src = Path(concierge.__file__).resolve().parents[1]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")]),
    }

    # Started from an empty directory. The test process itself reads no ``.env``
    # (``tests/_hermetic_settings.py``); this interpreter builds its settings the production way,
    # and the repo's ``.env`` — say ``CONCIERGE_ENV=staging`` — would fail the import under test
    # before the probe reached the buffer.
    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr[-2000:]
    lines = result.stdout.strip().splitlines()[-2:]
    assert lines == [
        "audio GapSkippingAudioJitterBuffer 16 4",
        "video JitterBuffer True True",
    ], result.stdout
