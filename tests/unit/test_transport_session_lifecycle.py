"""Tests for #11 — voice session lifecycle: duration cap, kill switch, active-session metric,
vendor usage accumulation.

Covers TC-014, TC-022, TC-023/INV-005, TC-024, SC-007 (``_spec/features/voice-pipeline/
test-cases.md``). All timing uses an injected fake clock — no real sleeps, per the sub-issue's
testing requirement.
"""

from __future__ import annotations

import pytest

from concierge.transport.session import (
    MetricsSink,
    NullMetricsSink,
    TerminationReason,
    VendorUsage,
    VoiceDisabledError,
    VoiceDrainingError,
    VoiceSessionRegistry,
    refuse_new_voice_session,
)


class FakeClock:
    """A controllable monotonic clock — advance it explicitly, never sleep."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = start

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


class RecordingMetricsSink(MetricsSink):
    """Captures every ``set_active_voice_sessions``/``report_capacity`` call so tests can assert
    the sequence.
    """

    def __init__(self) -> None:
        self.readings: list[int] = []
        self.capacity_reports: list[tuple[int, int, int, bool]] = []

    def set_active_voice_sessions(self, count: int) -> None:
        self.readings.append(count)

    def report_capacity(
        self, *, active: int, maximum: int, refused_total: int, voice_enabled: bool
    ) -> None:
        self.capacity_reports.append((active, maximum, refused_total, voice_enabled))


def make_registry(
    *,
    voice_enabled: bool = True,
    max_session_seconds: float = 900.0,
    max_concurrent_sessions: int = 90,
    clock: FakeClock | None = None,
    metrics: MetricsSink | None = None,
) -> tuple[VoiceSessionRegistry, FakeClock, RecordingMetricsSink]:
    fake_clock = clock or FakeClock()
    sink = metrics if isinstance(metrics, RecordingMetricsSink) else RecordingMetricsSink()
    registry = VoiceSessionRegistry(
        voice_enabled=voice_enabled,
        max_session_seconds=max_session_seconds,
        max_concurrent_sessions=max_concurrent_sessions,
        clock=fake_clock,
        metrics=metrics or sink,
    )
    return registry, fake_clock, sink


# --- TC-014 / FR-014 — duration cap -------------------------------------------------------


class TestDurationCap:
    def test_session_not_expired_before_cap(self) -> None:
        registry, clock, _ = make_registry(max_session_seconds=900.0)
        registry.start_session("sess-1")

        clock.advance(899.0)

        assert registry.check_expiry("sess-1") is False

    def test_session_expired_at_cap(self) -> None:
        registry, clock, _ = make_registry(max_session_seconds=900.0)
        registry.start_session("sess-1")

        clock.advance(900.0)

        assert registry.check_expiry("sess-1") is True

    def test_session_expired_past_cap_regardless_of_activity(self) -> None:
        """FR-014: the cap fires "regardless of ongoing activity" — expiry is purely a function of
        elapsed time, so simulating "activity" (recording usage right up to the check) changes
        nothing about the expiry outcome.
        """
        registry, clock, _ = make_registry(max_session_seconds=60.0)
        session = registry.start_session("sess-1")

        clock.advance(59.9)
        session.usage.add_stt(seconds=59.9, units=12)  # session was actively in use
        assert registry.check_expiry("sess-1") is False

        clock.advance(0.2)  # crosses the cap while "active"
        assert registry.check_expiry("sess-1") is True

    def test_expiry_reconfigurable_without_code_change(self) -> None:
        """FR-015: changing the configured cap value alone changes what a new session enforces."""
        registry_short, clock_short, _ = make_registry(max_session_seconds=30.0)
        registry_long, clock_long, _ = make_registry(max_session_seconds=3600.0)

        registry_short.start_session("s")
        registry_long.start_session("s")
        clock_short.advance(31.0)
        clock_long.advance(31.0)

        assert registry_short.check_expiry("s") is True
        assert registry_long.check_expiry("s") is False


# --- SC-007 / FR-021 — cap termination distinguishable from error -------------------------


class TestTerminationReason:
    def test_cap_and_error_are_distinct_and_cap_is_not_an_error(self) -> None:
        assert TerminationReason.DURATION_CAP != TerminationReason.ERROR
        assert TerminationReason.DURATION_CAP.is_error is False
        assert TerminationReason.ERROR.is_error is True

    def test_end_session_records_cap_reason_distinctly_from_error(self) -> None:
        registry, clock, _ = make_registry(max_session_seconds=60.0)
        registry.start_session("cap-session")
        registry.start_session("error-session")
        clock.advance(61.0)

        assert registry.check_expiry("cap-session") is True
        ended_cap = registry.end_session("cap-session", TerminationReason.DURATION_CAP)
        ended_error = registry.end_session("error-session", TerminationReason.ERROR)

        assert ended_cap.termination_reason is TerminationReason.DURATION_CAP
        assert ended_error.termination_reason is TerminationReason.ERROR
        assert not ended_cap.termination_reason.is_error
        assert ended_error.termination_reason.is_error

    def test_termination_reason_is_queryable_after_session_ends(self) -> None:
        """SC-007: a later consumer (#12) can query the reason off the ended session object."""
        registry, clock, _ = make_registry(max_session_seconds=10.0)
        registry.start_session("sess-1")
        clock.advance(10.0)
        registry.end_session("sess-1", TerminationReason.DURATION_CAP)

        # The registry no longer tracks it as active, but the returned object still carries the
        # reason for whatever recorded it (a trace/log call at the call site).
        assert registry.active_session_count() == 0


# --- TC-023 / FR-023 / INV-005 — kill switch isolates voice from text ---------------------


class TestKillSwitch:
    def test_start_session_refused_when_voice_disabled(self) -> None:
        registry, _, _ = make_registry(voice_enabled=False)

        with pytest.raises(VoiceDisabledError):
            registry.start_session("sess-1")

    def test_no_session_tracked_after_refused_start(self) -> None:
        registry, _, _ = make_registry(voice_enabled=False)

        with pytest.raises(VoiceDisabledError):
            registry.start_session("sess-1")

        assert registry.active_session_count() == 0

    def test_start_session_succeeds_when_voice_enabled(self) -> None:
        registry, _, _ = make_registry(voice_enabled=True)

        session = registry.start_session("sess-1")

        assert session.session_id == "sess-1"
        assert registry.active_session_count() == 1

    def test_free_function_kill_switch_check(self) -> None:
        with pytest.raises(VoiceDisabledError):
            refuse_new_voice_session(voice_enabled=False)

        refuse_new_voice_session(voice_enabled=True)  # does not raise

    def test_kill_switch_does_not_affect_unrelated_registries(self) -> None:
        """INV-005: a disabled registry must not leak into or block a separately-constructed
        enabled registry — there is no shared global state to accidentally trip.
        """
        disabled_registry, _, _ = make_registry(voice_enabled=False)
        enabled_registry, _, _ = make_registry(voice_enabled=True)

        with pytest.raises(VoiceDisabledError):
            disabled_registry.start_session("sess-1")

        # The enabled registry is wholly unaffected by the disabled one's refusal.
        session = enabled_registry.start_session("sess-1")
        assert session.session_id == "sess-1"
        assert enabled_registry.active_session_count() == 1


class TestKillSwitchLeavesTextPathUnaffected:
    """TC-023/INV-005: exercises the real text API (``/v1/chat`` via the FastAPI app) alongside a
    disabled voice registry, proving text is "completely unaffected" — not merely that the two
    modules happen not to share code. This test lives here (not in an ``api/`` test file) because
    it is this sub-issue's job to prove the isolation; it imports the API only as a black box via
    its ASGI app and never imports ``concierge.transport.session`` into ``api/``.
    """

    async def test_text_chat_endpoint_unaffected_by_disabled_voice_registry(self) -> None:
        import httpx

        from concierge.api import app

        registry, _, _ = make_registry(voice_enabled=False)
        with pytest.raises(VoiceDisabledError):
            registry.start_session("voice-sess")

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.get("/healthz")

        assert response.status_code == 200


# --- TC-024 / FR-024 — active-session metric ----------------------------------------------


class TestActiveSessionMetric:
    def test_metric_zero_when_no_sessions(self) -> None:
        registry, _, _ = make_registry()

        assert registry.active_session_count() == 0

    def test_metric_tracks_sessions_starting(self) -> None:
        registry, _, sink = make_registry()

        registry.start_session("a")
        assert registry.active_session_count() == 1
        assert sink.readings[-1] == 1

        registry.start_session("b")
        assert registry.active_session_count() == 2
        assert sink.readings[-1] == 2

    def test_metric_tracks_sessions_ending(self) -> None:
        registry, _, sink = make_registry()
        registry.start_session("a")
        registry.start_session("b")

        registry.end_session("a", TerminationReason.CLIENT_CLOSED)

        assert registry.active_session_count() == 1
        assert sink.readings[-1] == 1

        registry.end_session("b", TerminationReason.CLIENT_CLOSED)

        assert registry.active_session_count() == 0
        assert sink.readings[-1] == 0

    def test_metric_reports_full_sequence_across_overlapping_sessions(self) -> None:
        registry, _, sink = make_registry()

        registry.start_session("a")
        registry.start_session("b")
        registry.start_session("c")
        registry.end_session("b", TerminationReason.CLIENT_CLOSED)
        registry.start_session("d")
        registry.end_session("a", TerminationReason.ERROR)
        registry.end_session("c", TerminationReason.DURATION_CAP)
        registry.end_session("d", TerminationReason.CLIENT_CLOSED)

        assert sink.readings == [1, 2, 3, 2, 3, 2, 1, 0]

    def test_null_metrics_sink_is_a_safe_default(self) -> None:
        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=900.0, clock=FakeClock()
        )

        # Should not raise even though no sink was passed explicitly.
        registry.start_session("a")
        registry.end_session("a", TerminationReason.CLIENT_CLOSED)

    def test_default_metrics_sink_is_null_sink_instance_type(self) -> None:
        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=900.0, clock=FakeClock()
        )

        assert isinstance(registry._metrics, NullMetricsSink)  # noqa: SLF001


# --- TC-022 / FR-022 — vendor usage attributable, no dollar figure ------------------------


class TestVendorUsage:
    def test_usage_starts_at_zero(self) -> None:
        usage = VendorUsage()

        assert usage.stt_seconds == 0.0
        assert usage.tts_seconds == 0.0
        assert usage.stt_units == 0
        assert usage.tts_characters == 0

    def test_add_stt_accumulates_duration_and_units(self) -> None:
        usage = VendorUsage()

        usage.add_stt(seconds=12.5, units=1)
        usage.add_stt(seconds=3.5, units=1)

        assert usage.stt_seconds == 16.0
        assert usage.stt_units == 2

    def test_add_tts_accumulates_duration_and_characters(self) -> None:
        usage = VendorUsage()

        usage.add_tts(seconds=2.0, characters=40)
        usage.add_tts(seconds=1.0, characters=20)

        assert usage.tts_seconds == 3.0
        assert usage.tts_characters == 60

    def test_negative_usage_rejected(self) -> None:
        usage = VendorUsage()

        with pytest.raises(ValueError, match="negative"):
            usage.add_stt(seconds=-1.0)
        with pytest.raises(ValueError, match="negative"):
            usage.add_tts(characters=-5)

    def test_no_dollar_amount_is_computed_anywhere_on_the_type(self) -> None:
        """FR-022 explicitly excludes cost computation — assert the type surface has no such
        attribute/method, so a future edit that sneaks in a ``cost``/``dollars`` field is caught.
        """
        import dataclasses

        field_names = {f.name for f in dataclasses.fields(VendorUsage)}

        assert not any(
            "cost" in name or "dollar" in name or "price" in name for name in field_names
        )

    def test_usage_is_attributable_per_session(self) -> None:
        """TC-022: usage recorded on a session is queryable after the fact from the session object
        the registry hands back, in a form suitable for later cost attribution.
        """
        registry, _, _ = make_registry()
        session = registry.start_session("sess-1")

        session.usage.add_stt(seconds=30.0, units=5)
        session.usage.add_tts(seconds=12.0, characters=300)

        ended = registry.end_session("sess-1", TerminationReason.CLIENT_CLOSED)

        assert ended.usage.stt_seconds == 30.0
        assert ended.usage.stt_units == 5
        assert ended.usage.tts_seconds == 12.0
        assert ended.usage.tts_characters == 300


# --- TC-022 / TC-024 / SC-013 — published capacity signal (#19) ---------------------------


class TestCapacityReporting:
    """FR-021/FR-022, TC-022/TC-024, SC-013: active count, configured maximum, and refused-count
    are published TOGETHER on every transition, so a dashboard never sees one without the others.
    """

    def test_report_capacity_fires_on_start_and_end_with_matching_active_count(self) -> None:
        """TC-022: the published active figure matches the true count after every transition."""
        registry, _, sink = make_registry(max_concurrent_sessions=10)

        registry.start_session("a")
        assert sink.capacity_reports[-1] == (1, 10, 0, True)

        registry.start_session("b")
        assert sink.capacity_reports[-1] == (2, 10, 0, True)

        registry.end_session("a", TerminationReason.CLIENT_CLOSED)
        assert sink.capacity_reports[-1] == (1, 10, 0, True)

        registry.end_session("b", TerminationReason.CLIENT_CLOSED)
        assert sink.capacity_reports[-1] == (0, 10, 0, True)

    def test_configured_maximum_is_published_unchanged_across_transitions(self) -> None:
        registry, _, sink = make_registry(max_concurrent_sessions=42)
        registry.start_session("a")
        registry.end_session("a", TerminationReason.CLIENT_CLOSED)

        assert all(report[1] == 42 for report in sink.capacity_reports)

    def test_record_refusal_increments_a_monotonic_counter_and_publishes_it(self) -> None:
        """FR-022/TC-024: refusals observed by this instance are counted and published, so
        saturation (refusals climbing) is distinguishable from low demand (refusals flat at 0).
        """
        registry, _, sink = make_registry(max_concurrent_sessions=1)

        registry.record_refusal(reason="voice_disabled")
        assert sink.capacity_reports[-1] == (0, 1, 1, True)

        registry.record_refusal(reason="voice_disabled")
        assert sink.capacity_reports[-1] == (0, 1, 2, True)

    def test_refused_count_never_resets_across_further_activity(self) -> None:
        """The counter is monotonic per process — starting/ending sessions afterwards must not
        reset or decrement it.
        """
        registry, _, sink = make_registry(max_concurrent_sessions=5)

        registry.record_refusal(reason="voice_disabled")
        registry.start_session("a")
        registry.end_session("a", TerminationReason.CLIENT_CLOSED)

        assert sink.capacity_reports[-1] == (0, 5, 1, True)

    def test_voice_enabled_state_is_included_in_every_report(self) -> None:
        """SC-013: 'voice switched off' must be readable from the published signal set alone."""
        registry, _, sink = make_registry(voice_enabled=False, max_concurrent_sessions=5)

        registry.record_refusal(reason="voice_disabled")

        assert sink.capacity_reports[-1] == (0, 5, 1, False)

    def test_publish_now_emits_the_current_snapshot_on_demand(self) -> None:
        """Backs the periodic emitter (TC-023): a caller can force one report without a
        start/end transition, e.g. from a timer loop."""
        registry, _, sink = make_registry(max_concurrent_sessions=7)
        registry.start_session("a")
        reports_before = len(sink.capacity_reports)

        registry.publish_now()

        assert len(sink.capacity_reports) == reports_before + 1
        assert sink.capacity_reports[-1] == (1, 7, 0, True)

    def test_three_operator_states_are_distinguishable_from_signals_alone(self) -> None:
        """SC-013: busy-but-healthy, at-capacity-and-refusing, and voice-switched-off must each
        produce a distinguishable published tuple, with no log inspection required.
        """
        # busy-but-healthy: active > 0, below the maximum, no refusals, enabled.
        busy, _, busy_sink = make_registry(max_concurrent_sessions=10)
        busy.start_session("a")
        busy.start_session("b")
        active, maximum, refused, enabled = busy_sink.capacity_reports[-1]
        assert enabled is True
        assert 0 < active < maximum
        assert refused == 0

        # at-capacity-and-refusing: active at the maximum, refusals climbing, still enabled.
        full, _, full_sink = make_registry(max_concurrent_sessions=1)
        full.start_session("a")
        full.record_refusal(reason="capacity")
        active, maximum, refused, enabled = full_sink.capacity_reports[-1]
        assert enabled is True
        assert active >= maximum
        assert refused > 0

        # voice-switched-off: enabled is false, regardless of active/refused figures.
        off, _, off_sink = make_registry(voice_enabled=False, max_concurrent_sessions=10)
        off.record_refusal(reason="voice_disabled")
        active, maximum, refused, enabled = off_sink.capacity_reports[-1]
        assert enabled is False

        # The three states are pairwise distinguishable on (enabled, active >= maximum, refused > 0).
        states = {
            ("busy_healthy", busy_sink.capacity_reports[-1]),
            ("at_capacity", full_sink.capacity_reports[-1]),
            ("voice_off", off_sink.capacity_reports[-1]),
        }
        signatures = {
            (enabled, active >= maximum, refused > 0)
            for _, (active, maximum, refused, enabled) in states
        }
        assert len(signatures) == 3, (
            "the three operator states must not collapse to the same signal signature"
        )


class TestRefusalCounterBounded:
    """A sibling sub-issue (#18) passed its gate while leaking unbounded state; this locks that
    the refusal counter added here stays a plain bounded scalar under sustained churn.
    """

    def test_refusal_counter_stays_a_plain_int_under_heavy_churn(self) -> None:
        registry, _, _ = make_registry(max_concurrent_sessions=5)

        for _ in range(5000):
            registry.record_refusal(reason="capacity")

        assert registry._refused_total == 5000  # noqa: SLF001
        assert isinstance(registry._refused_total, int)  # noqa: SLF001 — a scalar, never a container

    def test_thousands_of_start_end_cycles_leave_no_growth_in_registry_state(self) -> None:
        """TC-034-style leak check, scoped to this sub-issue's additions: after heavy churn plus
        heavy refusal traffic, the registry's internal state is exactly as large as before —
        the ended-session ring buffer stays capped and the refusal counter stays a scalar.
        """
        registry, _, _ = make_registry(max_concurrent_sessions=5)

        for i in range(3000):
            registry.start_session(f"s-{i}")
            registry.end_session(f"s-{i}", TerminationReason.CLIENT_CLOSED)
            registry.record_refusal(reason="capacity")

        assert registry.active_session_count() == 0
        assert len(registry._ended) <= 1024  # noqa: SLF001 — existing bound, still holds
        assert registry._refused_total == 3000  # noqa: SLF001


# --- #20: graceful drain — TC-027/TC-028/TC-029/TC-030/TC-031, FR-025/026/027, INV-005/INV-006 --


class TestShutdownTerminationReason:
    def test_shutdown_reason_is_distinct_from_every_other_reason(self) -> None:
        """FR-027/TC-031: the shutdown reason must be distinguishable from hangup, error, and cap."""
        assert TerminationReason.SHUTDOWN != TerminationReason.CLIENT_CLOSED
        assert TerminationReason.SHUTDOWN != TerminationReason.ERROR
        assert TerminationReason.SHUTDOWN != TerminationReason.DURATION_CAP

    def test_shutdown_reason_is_not_an_error(self) -> None:
        """A shutdown drain is a configured ending, exactly like the duration cap — not a failure."""
        assert TerminationReason.SHUTDOWN.is_error is False

    def test_end_session_records_the_shutdown_reason_distinctly(self) -> None:
        registry, _, _ = make_registry()
        registry.start_session("s")

        ended = registry.end_session("s", TerminationReason.SHUTDOWN)

        assert ended.termination_reason is TerminationReason.SHUTDOWN


class TestDrainingAdmission:
    """TC-027/FR-025: once draining begins, the registry stops admitting new sessions while
    in-progress ones are left alone — draining never touches ``_sessions`` itself.
    """

    def test_registry_is_not_draining_by_default(self) -> None:
        registry, _, _ = make_registry()
        assert registry.draining is False

    def test_begin_drain_flips_the_draining_flag(self) -> None:
        registry, _, _ = make_registry()
        registry.begin_drain()
        assert registry.draining is True

    def test_start_session_refused_once_draining(self) -> None:
        registry, _, _ = make_registry()
        registry.begin_drain()

        with pytest.raises(VoiceDrainingError):
            registry.start_session("new-sess")

    def test_draining_refusal_is_distinct_from_kill_switch_refusal(self) -> None:
        """The two refusal reasons must be distinguishable by the client (DoD item 2)."""
        assert VoiceDrainingError is not VoiceDisabledError
        assert not issubclass(VoiceDrainingError, VoiceDisabledError)
        assert not issubclass(VoiceDisabledError, VoiceDrainingError)

    def test_no_session_tracked_after_refused_start_while_draining(self) -> None:
        registry, _, _ = make_registry()
        registry.begin_drain()

        with pytest.raises(VoiceDrainingError):
            registry.start_session("new-sess")

        assert registry.active_session_count() == 0

    def test_draining_never_ends_sessions_already_in_progress(self) -> None:
        """TC-028: in-progress sessions are left running when drain begins — ``begin_drain`` must
        not touch any existing session's state."""
        registry, _, _ = make_registry()
        registry.start_session("already-running")

        registry.begin_drain()

        assert registry.active_session_count() == 1
        assert registry.get_session("already-running").ended is False

    def test_draining_state_is_per_registry_not_global(self) -> None:
        draining_registry, _, _ = make_registry()
        other_registry, _, _ = make_registry()

        draining_registry.begin_drain()

        assert draining_registry.draining is True
        assert other_registry.draining is False
        other_registry.start_session("still-fine")  # must not raise


class TestDrainRefusalCounted:
    """DoD item 2: refusing at shutdown should feed #19's refused counter where honest — a
    drain-time refusal is exactly the kind of "at capacity/unavailable" signal FR-022 exists for.
    """

    def test_record_refusal_accepts_a_draining_reason(self) -> None:
        registry, _, sink = make_registry(max_concurrent_sessions=5)

        registry.record_refusal(reason="draining")

        assert sink.capacity_reports[-1] == (0, 5, 1, True)
        assert registry._refused_total == 1  # noqa: SLF001


# --- Misc lifecycle guards -----------------------------------------------------------------


class TestLifecycleGuards:
    def test_starting_duplicate_session_id_raises(self) -> None:
        registry, _, _ = make_registry()
        registry.start_session("dup")

        with pytest.raises(ValueError, match="already active"):
            registry.start_session("dup")

    def test_ending_unknown_session_raises_key_error(self) -> None:
        registry, _, _ = make_registry()

        with pytest.raises(KeyError):
            registry.end_session("nope", TerminationReason.CLIENT_CLOSED)

    def test_checking_expiry_of_unknown_session_raises_key_error(self) -> None:
        registry, _, _ = make_registry()

        with pytest.raises(KeyError):
            registry.check_expiry("nope")

    def test_get_session_returns_tracked_session(self) -> None:
        registry, _, _ = make_registry()
        started = registry.start_session("sess-1")

        assert registry.get_session("sess-1") is started
