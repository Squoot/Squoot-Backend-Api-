"""Voice config guards (P3, ADR-0012) — FR-014/015/016/023, Assumptions A4/A5.

Mirrors ``test_config_guards.py``'s style: construct ``Settings`` directly (or clear the
``get_settings`` cache) so per-test env changes are actually observed, since the singleton is
``@lru_cache``'d.
"""

from __future__ import annotations

import pytest

from concierge.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_voice_max_session_seconds_is_config_driven(monkeypatch) -> None:
    """TC-015 — changing the cap alone changes what a freshly-built Settings reports."""
    monkeypatch.setenv("CONCIERGE_VOICE_MAX_SESSION_SECONDS", "600")
    assert Settings().voice_max_session_seconds == 600


def test_voice_sessions_are_uncapped_by_default(monkeypatch) -> None:
    """The app holds one session open for as long as it is foregrounded; a default cap would force
    it to re-dial every 15 minutes. The lease the cap used to stand in for is renewed by heartbeat.
    """
    monkeypatch.delenv("CONCIERGE_VOICE_MAX_SESSION_SECONDS", raising=False)
    assert Settings().voice_max_session_seconds is None


def test_a_blank_session_cap_means_uncapped_not_a_startup_crash(monkeypatch) -> None:
    monkeypatch.setenv("CONCIERGE_VOICE_MAX_SESSION_SECONDS", "")
    assert Settings().voice_max_session_seconds is None


def test_voice_lease_heartbeat_defaults_well_inside_the_lease_ttl(monkeypatch) -> None:
    """squoot_be's dev lease TTL is 960s, so a 30s heartbeat survives many consecutive failures —
    and a session whose lease squoot_be evicted for the caller's newer one (newest line wins) on
    another task hears the 404 and ends within 30 s."""
    monkeypatch.delenv("CONCIERGE_VOICE_LEASE_HEARTBEAT_SECONDS", raising=False)
    assert Settings().voice_lease_heartbeat_seconds == 30.0

    monkeypatch.setenv("CONCIERGE_VOICE_LEASE_HEARTBEAT_SECONDS", "120")
    assert Settings().voice_lease_heartbeat_seconds == 120.0


def test_a_non_positive_lease_heartbeat_fails_fast(monkeypatch) -> None:
    """A zero interval would heartbeat in a tight loop for every live session."""
    monkeypatch.setenv("CONCIERGE_VOICE_LEASE_HEARTBEAT_SECONDS", "0")
    with pytest.raises(ValueError, match="voice_lease_heartbeat_seconds"):
        Settings()


def test_voice_connect_greeting_is_silent_by_default(monkeypatch) -> None:
    """The caller opens the conversation, so the concierge says nothing on connect.

    Empty is the default rather than the handler being deleted: FR-017 (#22) still holds that the
    text is configuration, so setting a phrase brings the greeting back with no code change.
    """
    monkeypatch.delenv("CONCIERGE_VOICE_CONNECT_GREETING", raising=False)
    assert Settings().voice_connect_greeting == ""

    monkeypatch.setenv("CONCIERGE_VOICE_CONNECT_GREETING", "Hello there, I'm here.")
    assert Settings().voice_connect_greeting == "Hello there, I'm here."


def _set_non_voice_required(monkeypatch) -> None:
    """Satisfy every non-dev required value unrelated to voice, so only voice keys can fail."""
    monkeypatch.setenv("CONCIERGE_ENV", "production")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "us.anthropic.claude-x")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_DEEP", "us.anthropic.claude-x")
    monkeypatch.setenv("CONCIERGE_REDIS_URL", "redis://x:6379")


VOICE_KEYS = (
    "CONCIERGE_REALTIME_API_KEY",
    "CONCIERGE_BRAIN_BASE_URL",
    "CONCIERGE_VOICE_PERMISSION_SECRET",
)


def test_voice_enabled_in_production_requires_voice_keys(monkeypatch) -> None:
    """Non-dev + voice_enabled=true with missing keys fails fast, naming each missing var. The
    realtime vendor key is the voice key since the STT/TTS cascade (ADR-0012) was removed on
    2026-10-12: realtime is the only pipeline, so a voice service without it cannot answer a call."""
    _set_non_voice_required(monkeypatch)
    monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
    for var in VOICE_KEYS:
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(ValueError) as exc_info:
        Settings()

    message = str(exc_info.value)
    for var in VOICE_KEYS:
        assert var in message


def test_voice_disabled_in_production_does_not_require_voice_keys(monkeypatch) -> None:
    """voice_enabled=false must not demand any voice key, even in a production-like env."""
    _set_non_voice_required(monkeypatch)
    monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "false")
    for var in VOICE_KEYS:
        monkeypatch.delenv(var, raising=False)

    Settings()  # must not raise


def test_voice_enabled_in_production_passes_when_keys_present(monkeypatch) -> None:
    _set_non_voice_required(monkeypatch)
    monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
    monkeypatch.setenv("CONCIERGE_REALTIME_API_KEY", "sk-realtime-x")
    monkeypatch.setenv("CONCIERGE_BRAIN_BASE_URL", "http://svc-agents.local:8080")
    monkeypatch.setenv("CONCIERGE_VOICE_PERMISSION_SECRET", "shared-with-squoot-be")

    Settings()  # must not raise


def test_dev_imports_with_zero_env_set(monkeypatch) -> None:
    """Dev/CI must keep importing with no voice keys (or anything else) set."""
    monkeypatch.delenv("CONCIERGE_ENV", raising=False)
    Settings()  # must not raise


def test_stun_servers_property_parses_trims_and_drops_empties(monkeypatch) -> None:
    monkeypatch.setenv(
        "CONCIERGE_VOICE_STUN_SERVERS",
        " stun:stun1.example.com:19302 , stun:stun2.example.com:19302 ,, ",
    )
    settings = Settings()
    assert settings.voice_stun_server_urls == (
        "stun:stun1.example.com:19302",
        "stun:stun2.example.com:19302",
    )


def test_stun_servers_default_is_a_public_stun_server() -> None:
    settings = Settings()
    assert settings.voice_stun_servers
    assert settings.voice_stun_server_urls
    assert all(url.startswith("stun:") for url in settings.voice_stun_server_urls)


# --- #19: published capacity config (FR-021/FR-022) ----------------------------------------


def test_voice_max_concurrent_sessions_is_config_driven(monkeypatch) -> None:
    """FR-022: the published maximum comes from configuration, with a documented sensible default —
    never hardcoded downstream."""
    monkeypatch.delenv("CONCIERGE_VOICE_MAX_CONCURRENT_SESSIONS", raising=False)
    assert Settings().voice_max_concurrent_sessions == 90

    monkeypatch.setenv("CONCIERGE_VOICE_MAX_CONCURRENT_SESSIONS", "50")
    assert Settings().voice_max_concurrent_sessions == 50


def test_voice_metrics_emit_interval_seconds_is_config_driven(monkeypatch) -> None:
    """TC-023: the periodic-emit cadence is configurable, not a hardcoded constant."""
    monkeypatch.delenv("CONCIERGE_VOICE_METRICS_EMIT_INTERVAL_SECONDS", raising=False)
    assert Settings().voice_metrics_emit_interval_seconds == 30.0

    monkeypatch.setenv("CONCIERGE_VOICE_METRICS_EMIT_INTERVAL_SECONDS", "10")
    assert Settings().voice_metrics_emit_interval_seconds == 10.0


# --- #20: graceful drain config (FR-026, A6) -------------------------------------------------


def test_voice_drain_timeout_seconds_is_config_driven(monkeypatch) -> None:
    """FR-026: the shutdown wait bound is configurable, not a hardcoded constant."""
    monkeypatch.delenv("CONCIERGE_VOICE_DRAIN_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("CONCIERGE_VOICE_MAX_SESSION_SECONDS", raising=False)
    assert Settings().voice_drain_timeout_seconds == 930.0

    monkeypatch.setenv("CONCIERGE_VOICE_DRAIN_TIMEOUT_SECONDS", "1200")
    assert Settings().voice_drain_timeout_seconds == 1200.0


def test_voice_drain_timeout_is_not_checked_against_an_absent_cap(monkeypatch) -> None:
    """A6 only means something with a cap: an uncapped session has no length the drain bound could
    fall short of, so any bound is accepted — including one far below the old 900s cap."""
    monkeypatch.delenv("CONCIERGE_VOICE_MAX_SESSION_SECONDS", raising=False)
    monkeypatch.setenv("CONCIERGE_VOICE_DRAIN_TIMEOUT_SECONDS", "60")

    settings = Settings()  # must not raise
    assert settings.voice_max_session_seconds is None
    assert settings.voice_drain_timeout_seconds == 60.0


def test_voice_drain_timeout_below_session_cap_fails_fast(monkeypatch) -> None:
    """A6, enforced: a misconfigured bound shorter than the session cap must refuse to start,
    not silently cut long calls off during a deploy."""
    monkeypatch.setenv("CONCIERGE_VOICE_MAX_SESSION_SECONDS", "900")
    monkeypatch.setenv("CONCIERGE_VOICE_DRAIN_TIMEOUT_SECONDS", "300")

    with pytest.raises(ValueError, match="VOICE_DRAIN_TIMEOUT_SECONDS"):
        Settings()


def test_voice_drain_timeout_equal_to_session_cap_is_allowed(monkeypatch) -> None:
    """A6 says 'at or above' — equal is the boundary case and must be accepted."""
    monkeypatch.setenv("CONCIERGE_VOICE_MAX_SESSION_SECONDS", "900")
    monkeypatch.setenv("CONCIERGE_VOICE_DRAIN_TIMEOUT_SECONDS", "900")

    settings = Settings()  # must not raise
    assert settings.voice_drain_timeout_seconds == 900.0


def test_realtime_rotation_defaults_inside_the_vendors_60_minute_limit(monkeypatch) -> None:
    """OpenAI ends a Realtime session at 60 minutes; the default leaves ten to find a quiet moment."""
    monkeypatch.delenv("CONCIERGE_REALTIME_ROTATE_AFTER_SECONDS", raising=False)
    assert Settings().realtime_rotate_after_seconds == 3000.0

    monkeypatch.setenv("CONCIERGE_REALTIME_ROTATE_AFTER_SECONDS", "1200")
    assert Settings().realtime_rotate_after_seconds == 1200.0


def test_a_blank_realtime_rotation_disables_scheduled_rotation(monkeypatch) -> None:
    monkeypatch.setenv("CONCIERGE_REALTIME_ROTATE_AFTER_SECONDS", "")
    assert Settings().realtime_rotate_after_seconds is None


def test_a_non_positive_realtime_rotation_fails_fast(monkeypatch) -> None:
    monkeypatch.setenv("CONCIERGE_REALTIME_ROTATE_AFTER_SECONDS", "0")
    with pytest.raises(ValueError, match="realtime_rotate_after_seconds"):
        Settings()


def test_the_release_tail_defaults_to_the_turn_signals_own(monkeypatch) -> None:
    """How long the gate stays open after a push-to-talk release for the caller's last words
    (``transport/turn_signal.py``, U2); every millisecond of it is added to each reply."""
    from concierge.transport.turn_signal import RELEASE_TAIL_SECONDS

    monkeypatch.delenv("CONCIERGE_VOICE_RELEASE_TAIL_SECONDS", raising=False)
    assert Settings().voice_release_tail_seconds == RELEASE_TAIL_SECONDS == 0.12

    monkeypatch.setenv("CONCIERGE_VOICE_RELEASE_TAIL_SECONDS", "0.2")
    assert Settings().voice_release_tail_seconds == 0.2


@pytest.mark.parametrize("seconds", ["0", "0.5"])
def test_the_release_tail_may_be_anything_from_none_to_half_a_second(monkeypatch, seconds) -> None:
    monkeypatch.setenv("CONCIERGE_VOICE_RELEASE_TAIL_SECONDS", seconds)
    assert Settings().voice_release_tail_seconds == float(seconds)


@pytest.mark.parametrize("seconds", ["-0.01", "0.51"])
def test_a_release_tail_out_of_bounds_fails_fast(monkeypatch, seconds) -> None:
    """Negative is meaningless; past half a second the tail is reply latency, not lost words."""
    monkeypatch.setenv("CONCIERGE_VOICE_RELEASE_TAIL_SECONDS", seconds)
    with pytest.raises(ValueError, match="voice_release_tail_seconds"):
        Settings()


def test_the_realtime_wait_ack_defaults_to_every_fifteen_seconds(monkeypatch) -> None:
    """A delegation still running at 15s is covered, and again every 15s (dev, 2026-10-06: a 15s
    brain turn was 15s of silence). Every phrase is about the wait, never the work."""
    monkeypatch.delenv("CONCIERGE_VOICE_REALTIME_WAIT_ACK_AFTER_SECONDS", raising=False)
    monkeypatch.delenv("CONCIERGE_VOICE_REALTIME_WAIT_ACK_PHRASES", raising=False)
    settings = Settings()
    assert settings.voice_realtime_wait_ack_after_seconds == 15.0
    assert len(settings.voice_realtime_wait_ack_phrases) >= 2
    assert all(phrase.strip() for phrase in settings.voice_realtime_wait_ack_phrases)


def test_the_realtime_opening_ack_greets_by_name_by_default(monkeypatch) -> None:
    """A conversation's first delegation from a silent reply is greeted at once (dev,
    2026-10-07: the cue alone left 15s of silence); every phrase names the caller."""
    monkeypatch.delenv("CONCIERGE_VOICE_REALTIME_OPENING_ACK_PHRASES", raising=False)
    phrases = Settings().voice_realtime_opening_ack_phrases
    assert len(phrases) >= 2
    assert all("{name}" in phrase for phrase in phrases)


def test_the_realtime_opening_ack_can_be_turned_off(monkeypatch) -> None:
    monkeypatch.setenv("CONCIERGE_VOICE_REALTIME_OPENING_ACK_PHRASES", "[]")
    assert Settings().voice_realtime_opening_ack_phrases == ()


def test_the_realtime_path_transcribes_the_caller_by_default(monkeypatch) -> None:
    """The client's chat shows the caller's words, and the gate answer checks against them.

    The full model, not mini: on the 2026-10-09 call gpt-4o-mini-transcribe heard "quarter past
    nine" as "What the fuck's nine?", and that transcript is what the confirm gate reads."""
    monkeypatch.delenv("CONCIERGE_VOICE_REALTIME_INPUT_TRANSCRIPTION_MODEL", raising=False)
    assert Settings().voice_realtime_input_transcription_model == "gpt-4o-transcribe"

    monkeypatch.setenv(
        "CONCIERGE_VOICE_REALTIME_INPUT_TRANSCRIPTION_MODEL", "gpt-4o-mini-transcribe"
    )
    assert Settings().voice_realtime_input_transcription_model == "gpt-4o-mini-transcribe"


def test_a_blank_realtime_transcription_model_turns_transcription_off(monkeypatch) -> None:
    monkeypatch.setenv("CONCIERGE_VOICE_REALTIME_INPUT_TRANSCRIPTION_MODEL", "")
    assert Settings().voice_realtime_input_transcription_model is None


def test_the_realtime_path_transcribes_in_english_by_default(monkeypatch) -> None:
    """Auto-detect misheard a short English "yes" (2026-10-08); the language is pinned."""
    monkeypatch.delenv("CONCIERGE_VOICE_REALTIME_INPUT_TRANSCRIPTION_LANGUAGE", raising=False)
    assert Settings().voice_realtime_input_transcription_language == "en"

    monkeypatch.setenv("CONCIERGE_VOICE_REALTIME_INPUT_TRANSCRIPTION_LANGUAGE", "fr")
    assert Settings().voice_realtime_input_transcription_language == "fr"


def test_a_blank_realtime_transcription_language_auto_detects(monkeypatch) -> None:
    monkeypatch.setenv("CONCIERGE_VOICE_REALTIME_INPUT_TRANSCRIPTION_LANGUAGE", "")
    assert Settings().voice_realtime_input_transcription_language is None


def test_the_realtime_wait_ack_can_be_turned_off(monkeypatch) -> None:
    monkeypatch.setenv("CONCIERGE_VOICE_REALTIME_WAIT_ACK_AFTER_SECONDS", "0")
    monkeypatch.setenv("CONCIERGE_VOICE_REALTIME_WAIT_ACK_PHRASES", "[]")
    settings = Settings()  # must not raise
    assert settings.voice_realtime_wait_ack_after_seconds == 0.0
    assert settings.voice_realtime_wait_ack_phrases == ()
