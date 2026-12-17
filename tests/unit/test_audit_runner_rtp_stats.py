"""Audit N5: the caller's inbound audio RTP counters are logged, to tell uplink loss from ours.

One dev call delivered about a sixth of the audio the caller held the button for, and nothing in
the logs said whether the packets never arrived (the phone's uplink) or arrived and were lost in the
service. aiortc counts them per received stream; the voice service now logs the caller's inbound
audio ``packetsReceived``, ``packetsLost`` and ``jitter`` (RTP timestamp units, as aiortc reports
it) when the session ends, and every 30 s while it runs. Numbers and the call id only, never an
address or an SSRC (FR-064, FR-080); a stats failure is logged by type and never touches the call.

Runs through the real app, its real offer route, Pipecat's real request handler, Pipecat's own
connection class and the real ``_run_voice_session``, with T-5's harness; the peer connection's
``getStats`` is stood in for, as no media flows in a unit test.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import UTC, datetime
from typing import Any

import pytest
from aiortc.stats import RTCInboundRtpStreamStats, RTCOutboundRtpStreamStats, RTCStatsReport

import concierge.transport.runner as runner_module
from concierge.config import get_settings

from .test_vcr_t05_dead_path_signs import _LEASE, _settle, _until, _VoiceApp

_RUNNER_LOGGER = "concierge.transport.runner"


@pytest.fixture(autouse=True)
def _clear_settings_cache(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv("CONCIERGE_VOICE_GRACE_WINDOW_SECONDS", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _inbound(kind: str, received: int, lost: int, jitter: int, ssrc: int) -> Any:
    return RTCInboundRtpStreamStats(
        timestamp=datetime.now(UTC),
        type="inbound-rtp",
        id=f"inbound-rtp_{ssrc}",
        ssrc=ssrc,
        kind=kind,
        transportId="transport_1",
        packetsReceived=received,
        packetsLost=lost,
        jitter=jitter,
    )


def _report(*stats: Any) -> RTCStatsReport:
    report = RTCStatsReport()
    for entry in stats:
        report.add(entry)
    return report


def _stand_in_stats(peer: Any, report: RTCStatsReport | Exception) -> list[int]:
    calls: list[int] = []

    async def _get_stats() -> RTCStatsReport:
        calls.append(1)
        if isinstance(report, Exception):
            raise report
        return report

    peer.pc.getStats = _get_stats
    return calls


def _stand_in_stats_sequence(peer: Any, *reports: RTCStatsReport) -> list[int]:
    """``getStats`` answers with each report in turn, then keeps answering with the last."""
    calls: list[int] = []

    async def _get_stats() -> RTCStatsReport:
        calls.append(1)
        return reports[min(len(calls), len(reports)) - 1]

    peer.pc.getStats = _get_stats
    return calls


def _stats_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == _RUNNER_LOGGER and "inbound audio" in r.getMessage()
    ]


async def _end_call(app: _VoiceApp) -> None:
    await app.tasks[0].cancel()
    await _until(lambda: bool(app.reporter.reports))
    await _settle()


async def test_the_callers_inbound_audio_counters_are_logged_when_the_session_ends(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=_RUNNER_LOGGER)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        _stand_in_stats(
            peer,
            _report(
                _inbound("audio", received=1200, lost=240, jitter=960, ssrc=424242),
                _inbound("video", received=9, lost=9, jitter=9, ssrc=515151),
                RTCOutboundRtpStreamStats(
                    timestamp=datetime.now(UTC),
                    type="outbound-rtp",
                    id="outbound-rtp_1",
                    ssrc=616161,
                    kind="audio",
                    transportId="transport_1",
                    packetsSent=5000,
                    bytesSent=1,
                    trackId="t",
                ),
            ),
        )

        await _end_call(app)

        [line] = [m for m in _stats_lines(caplog) if "session end" in m]
        assert "packets_received=1200" in line
        assert "packets_lost=240" in line
        assert "loss_pct=16.7" in line
        assert "jitter_rtp_units=960" in line
        assert "streams=1" in line
        assert "startup_lost=n/a" in line, "the caller's audio was never read on this path"
        assert "424242" not in line, "an SSRC is not logged"
        assert app.reported() == [(_LEASE, "client_closed")]
    finally:
        await app.aclose()


async def test_a_path_that_received_no_audio_logs_zero(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=_RUNNER_LOGGER)
    app = _VoiceApp(monkeypatch)
    try:
        await app.start_call()  # no media flows: aiortc's own report has no inbound stream

        await _end_call(app)

        [line] = [m for m in _stats_lines(caplog) if "session end" in m]
        assert "packets_received=0" in line
        assert "streams=0" in line
    finally:
        await app.aclose()


async def test_the_counters_are_logged_periodically_while_the_call_runs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=_RUNNER_LOGGER)
    monkeypatch.setattr(runner_module, "_INBOUND_AUDIO_STATS_EVERY_SECONDS", 0.05)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        calls = _stand_in_stats(peer, _report(_inbound("audio", 50, 1, 12, ssrc=1)))

        await _until(lambda: len(calls) >= 2)

        during = [m for m in _stats_lines(caplog) if "in call" in m]
        assert len(during) >= 2
        assert "packets_received=50" in during[0]
        app.assert_live("while its counters are logged")
    finally:
        await app.aclose()


async def test_a_stats_failure_never_touches_the_call(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=_RUNNER_LOGGER)
    monkeypatch.setattr(runner_module, "_INBOUND_AUDIO_STATS_EVERY_SECONDS", 0.05)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        calls = _stand_in_stats(peer, RuntimeError("stats exploded 203.0.113.7"))

        await _until(lambda: len(calls) >= 2)
        app.assert_live("after the stats failed")

        await _end_call(app)

        assert app.reported() == [(_LEASE, "client_closed")]
        failures = [m for m in _stats_lines(caplog) if "unavailable" in m]
        assert failures and all("RuntimeError" in m for m in failures)
        assert not any("203.0.113.7" in r.getMessage() for r in caplog.records)
    finally:
        await app.aclose()


async def test_loss_is_counted_from_the_first_read_of_the_callers_audio(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Pipecat's audio track turns aiortc's receiver off when it is made and on at its first read,
    and aiortc drops what arrives while it is off before counting it: the first packet counted
    after that jumps the sequence by every packet dropped, and they read as lost. Measured on a
    local loopback with no real gap: 37-54 packets, once per call, before any press. Loss is
    counted from the first packet counted after the first read; the startup gap is its own field.
    """
    caplog.set_level(logging.INFO, logger=_RUNNER_LOGGER)
    monkeypatch.setattr(runner_module, "_INBOUND_AUDIO_BASELINE_POLL_SECONDS", 0.01)
    app = _VoiceApp(monkeypatch)
    reading: asyncio.Task[Any] | None = None
    track: Any = None
    try:
        peer = await app.start_call()
        peer.pc.addTransceiver("audio", direction="recvonly")
        reads = _stand_in_stats_sequence(
            peer,
            # Counted before Pipecat's track turned the receiver off, then nothing until read.
            _report(_inbound("audio", received=60, lost=0, jitter=0, ssrc=424242)),
            # The first packet counted after the first read: 45 dropped packets read as lost.
            _report(_inbound("audio", received=61, lost=45, jitter=0, ssrc=424242)),
            # The session's end: 1000 more packets, 5 of them really lost.
            _report(_inbound("audio", received=1061, lost=50, jitter=480, ssrc=424242)),
        )
        track = peer.audio_input_track()
        reading = asyncio.create_task(track.recv())
        await _until(lambda: len(reads) == 2)
        await _settle()

        await _end_call(app)

        [line] = [m for m in _stats_lines(caplog) if "session end" in m]
        assert "packets_received=1000" in line
        assert "packets_lost=5" in line
        assert "loss_pct=0.5" in line
        assert "startup_lost=45" in line
        assert "jitter_rtp_units=480" in line
    finally:
        if reading is not None:
            reading.cancel()
            with contextlib.suppress(BaseException):
                await reading
        if track is not None:
            track.stop()
        await app.aclose()
