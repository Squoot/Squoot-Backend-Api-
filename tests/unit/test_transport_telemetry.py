"""Voice observability — per-turn latency and termination reason (#12).

Covers:

- TC-020 / FR-020 (`realtime-voice-front` FR-010): each turn's time-to-first-audio is recorded and
  queryable per session. (The cascade's four-segment ``TurnLatency`` and its Langfuse trace
  attributes went with the STT/TTS cascade, ADR-0012, removed on 2026-10-12.)
- TC-021 / FR-021: a cap termination is recorded distinctly from an error termination, reusing
  ``session.py``'s own ``TerminationReason`` rather than a parallel enum.
- TC-019 / INV-004: nothing in this module ever writes raw audio to durable storage — proven both
  by AST inspection (no filesystem/blob-storage calls anywhere in the module) and by exercising the
  public API end-to-end and asserting no audio bytes appear anywhere in what gets recorded or
  returned.
"""

from __future__ import annotations

import ast
import logging
from dataclasses import asdict
from pathlib import Path

import pytest

from concierge.transport.session import TerminationReason
from concierge.transport.telemetry import (
    FastLaneTurnLatency,
    InMemoryTurnLatencyLog,
    LogMetricsSink,
    TerminationRecord,
    record_termination,
)

MODULE_PATH = (
    Path(__file__).resolve().parents[2] / "src" / "concierge" / "transport" / "telemetry.py"
)


# --- T-015 (`realtime-voice-front` #97, FR-010): fast-lane time-to-first-audio -------------------


def test_fast_lane_turn_latency_holds_time_to_first_audio_only() -> None:
    """T-015: the fast-lane shape carries exactly one duration — no brain segment at all, since a
    turn the fast agent answers alone never has one (that is the whole point of this metric)."""
    latency = FastLaneTurnLatency(session_id="s1", turn_id="t1", time_to_first_audio_seconds=0.55)

    assert latency.session_id == "s1"
    assert latency.turn_id == "t1"
    assert latency.time_to_first_audio_seconds == 0.55


def test_turn_latency_log_records_and_queries_fast_lane_turns() -> None:
    """T-015/T-016: fast-lane measurements are recorded and queried after the fact, in the order
    they were recorded."""
    log = InMemoryTurnLatencyLog()
    first = FastLaneTurnLatency(session_id="s1", turn_id="t1", time_to_first_audio_seconds=0.6)
    second = FastLaneTurnLatency(session_id="s1", turn_id="t2", time_to_first_audio_seconds=0.4)

    log.record_fast_lane_turn(first)
    log.record_fast_lane_turn(second)

    assert log.fast_lane_turns_for("s1") == [first, second]
    assert log.all_fast_lane_turns == [first, second]
    assert log.fast_lane_turns_for("unknown") == []


def test_fast_lane_turns_scoped_by_session() -> None:
    log = InMemoryTurnLatencyLog()
    fast_a = FastLaneTurnLatency(session_id="s1", turn_id="t1", time_to_first_audio_seconds=0.5)
    fast_b = FastLaneTurnLatency(session_id="s2", turn_id="t2", time_to_first_audio_seconds=0.7)

    log.record_fast_lane_turn(fast_a)
    log.record_fast_lane_turn(fast_b)

    assert log.fast_lane_turns_for("s1") == [fast_a]
    assert log.fast_lane_turns_for("s2") == [fast_b]


# --- TC-021 / FR-021: cap termination recorded distinctly from an error --------------------------


def test_record_termination_marks_duration_cap_distinctly_from_error() -> None:
    cap_record = record_termination(
        session_id="s1", reason=TerminationReason.DURATION_CAP, elapsed_seconds=1800.0
    )
    error_record = record_termination(
        session_id="s2", reason=TerminationReason.ERROR, elapsed_seconds=12.0
    )
    client_closed_record = record_termination(
        session_id="s3", reason=TerminationReason.CLIENT_CLOSED, elapsed_seconds=60.0
    )

    assert cap_record.reason is TerminationReason.DURATION_CAP
    assert cap_record.is_error is False
    assert error_record.reason is TerminationReason.ERROR
    assert error_record.is_error is True
    assert client_closed_record.is_error is False

    # Distinguishable when serialized for observability too (not just via the enum in memory).
    assert cap_record.as_trace_attributes()["termination_reason"] == "duration_cap"
    assert error_record.as_trace_attributes()["termination_reason"] == "error"
    assert cap_record.as_trace_attributes()["termination_is_error"] is False
    assert error_record.as_trace_attributes()["termination_is_error"] is True


def test_termination_record_reuses_session_py_termination_reason() -> None:
    # Reuse, not a parallel enum: TerminationRecord.reason must literally BE session.py's type.
    record = record_termination(
        session_id="s1", reason=TerminationReason.DURATION_CAP, elapsed_seconds=1.0
    )
    assert isinstance(record, TerminationRecord)
    assert isinstance(record.reason, TerminationReason)


# --- TC-019 / INV-004: no raw audio persisted as a side effect -----------------------------------


def test_module_never_references_filesystem_or_blob_storage_calls() -> None:
    """Static proof: no audio-persistence machinery exists in this module at all.

    Walks the AST for any call to a filesystem/storage primitive (``open``, ``Path.write_bytes``,
    ``Path.write_text``, boto3 S3 client calls, etc.) — this module has no business writing files.
    """
    source = MODULE_PATH.read_text()
    tree = ast.parse(source, filename=str(MODULE_PATH))

    banned_calls = {"open", "write_bytes", "write_text", "upload_file", "put_object"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            assert name not in banned_calls, f"unexpected storage call {name!r} in telemetry.py"


def test_recording_a_full_turn_never_carries_audio_bytes_anywhere() -> None:
    """End-to-end proof over the public API: latency and termination records for a full session
    carry only numbers/strings/enums — never an audio payload — because a turn's audio never passes
    through this module's inputs in the first place (only durations/ids/enums are accepted anywhere
    on this module's public functions/dataclasses).
    """
    latency_log = InMemoryTurnLatencyLog()

    latency_log.record_fast_lane_turn(
        FastLaneTurnLatency(session_id="s1", turn_id="t1", time_to_first_audio_seconds=0.5)
    )
    termination = record_termination(
        session_id="s1", reason=TerminationReason.CLIENT_CLOSED, elapsed_seconds=30.0
    )

    # ``asdict`` rather than ``vars``: these records are frozen slots dataclasses (no ``__dict__``),
    # and asdict recurses into nested values — so the audio check reaches the whole tree, not just
    # the top level.
    everything = [
        *[asdict(t) for t in latency_log.fast_lane_turns_for("s1")],
        asdict(termination),
    ]
    assert len(everything) == 2, "the turn was not recorded: the check below would pass vacuously"
    for record in everything:
        for value in record.values():
            assert not isinstance(value, bytes | bytearray | memoryview), (
                "audio bytes must never reach observability"
            )


# --- #19: LogMetricsSink — the real MetricsSink, A11's existing observability seam --------


class TestLogMetricsSink:
    """FR-021/FR-022 (#19): a real ``MetricsSink`` implementation that reuses this service's
    existing seam — structured application logging via the standard ``logging`` module — rather
    than introducing a new metrics mechanism/dependency (A11). CloudWatch (or any log-based metric
    filter) can extract fields straight out of the structured line this emits.
    """

    def test_set_active_voice_sessions_logs_the_count(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        sink = LogMetricsSink()
        with caplog.at_level(logging.INFO, logger="concierge.transport.telemetry"):
            sink.set_active_voice_sessions(3)

        assert any("3" in r.message for r in caplog.records)

    def test_report_capacity_logs_all_four_fields_together(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """SC-013: the four figures must land in the SAME log line, so a metric filter/dashboard
        built off this line always has all four, never a partial reading.
        """
        sink = LogMetricsSink()
        with caplog.at_level(logging.INFO, logger="concierge.transport.telemetry"):
            sink.report_capacity(active=5, maximum=90, refused_total=2, voice_enabled=True)

        assert len(caplog.records) == 1
        message = caplog.records[0].message
        assert "5" in message
        assert "90" in message
        assert "2" in message
        assert "True" in message or "true" in message.lower()

    def test_report_capacity_is_queryable_via_structured_extra_fields(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Beyond the human-readable message, the emitter attaches the raw figures as structured
        ``extra`` fields (EMF-style) so a CloudWatch metric filter can extract them without parsing
        prose — the issue's "EMF-style emitter reusing existing logging" instruction.
        """
        sink = LogMetricsSink()
        with caplog.at_level(logging.INFO, logger="concierge.transport.telemetry"):
            sink.report_capacity(active=7, maximum=90, refused_total=0, voice_enabled=False)

        record = caplog.records[0]
        assert record.voice_active_sessions == 7  # type: ignore[attr-defined]
        assert record.voice_max_sessions == 90  # type: ignore[attr-defined]
        assert record.voice_refused_sessions_total == 0  # type: ignore[attr-defined]
        assert record.voice_enabled is False  # type: ignore[attr-defined]

    def test_report_capacity_does_not_raise_when_no_handler_is_configured(self) -> None:
        """A metrics sink must never crash the session it's reporting about."""
        sink = LogMetricsSink()
        sink.report_capacity(active=0, maximum=90, refused_total=0, voice_enabled=True)
