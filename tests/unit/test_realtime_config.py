"""Realtime-vendor config guards (FR-002, FR-020; ADR-0014).

FR-020: the realtime vendor credential must be bound to a configuration name of its own,
distinct from the brain's model credential(s) — `CONCIERGE_OPENAI_API_KEY` is already occupied
by a DeepSeek key (`openai_base_url` points at https://api.deepseek.com), so reusing that name
for the realtime vendor would silently repoint the brain. Mirrors `test_config_guards.py`'s
style: construct `Settings` directly (or clear the `get_settings` cache) so per-test env changes
are actually observed, since the singleton is `@lru_cache`'d.
"""

from __future__ import annotations

import pytest

from concierge.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


# --- T-037: the realtime credential is isolated from the brain's (FR-020) ------------------------


def test_setting_the_realtime_credential_leaves_the_brain_credential_and_url_unchanged(
    monkeypatch,
) -> None:
    """T-037: configuring the realtime vendor must not touch `openai_api_key` or
    `openai_base_url` — the DeepSeek-occupied brain credential/URL (bedrock_endpoint='openai')."""
    monkeypatch.delenv("CONCIERGE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CONCIERGE_OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("CONCIERGE_REALTIME_API_KEY", "rt-test-key")
    monkeypatch.setenv("CONCIERGE_REALTIME_BASE_URL", "https://api.openai.com/v1/realtime")

    settings = Settings()

    assert settings.realtime_api_key == "rt-test-key"
    assert settings.openai_api_key == "", "brain credential must stay untouched"
    assert settings.openai_base_url == "", "brain base URL must stay untouched"


def test_positive_control_setting_the_brain_credential_does_change_it(monkeypatch) -> None:
    """T-037 paired positive control: proves the assertion above is capable of failing.

    Without this, "the brain credential is unchanged" could pass vacuously because nothing ever
    sets it in this test module. Setting `CONCIERGE_OPENAI_API_KEY`/`CONCIERGE_OPENAI_BASE_URL`
    directly (the DeepSeek path) MUST change `openai_api_key`/`openai_base_url` — demonstrating
    the field really is env-driven and the negative assertion was a real check, not a no-op.
    """
    monkeypatch.delenv("CONCIERGE_REALTIME_API_KEY", raising=False)
    monkeypatch.setenv("CONCIERGE_OPENAI_API_KEY", "sk-deepseek-test")
    monkeypatch.setenv("CONCIERGE_OPENAI_BASE_URL", "https://api.deepseek.com")

    settings = Settings()

    assert settings.openai_api_key == "sk-deepseek-test"
    assert settings.openai_base_url == "https://api.deepseek.com"
    assert settings.realtime_api_key == "", "the realtime credential must stay untouched too"


def test_realtime_credential_is_also_isolated_from_the_direct_openai_provider(monkeypatch) -> None:
    """FR-020's isolation extends to `openai_direct_api_key` too — the brain's per-tier-routed
    direct-OpenAI provider credential is a second name the realtime key must not collide with."""
    monkeypatch.delenv("CONCIERGE_OPENAI_DIRECT_API_KEY", raising=False)
    monkeypatch.setenv("CONCIERGE_REALTIME_API_KEY", "rt-test-key")

    settings = Settings()

    assert settings.realtime_api_key == "rt-test-key"
    assert settings.openai_direct_api_key == ""


# --- T-038: the setting name is bound by a real Settings field -----------------------------------


def test_realtime_credential_env_var_is_bound_to_a_settings_field(monkeypatch) -> None:
    """T-038: injecting CONCIERGE_REALTIME_API_KEY must land on the resolved Settings object —
    proving the name is not a typo/no-op the way an unbound env var would silently be."""
    monkeypatch.setenv("CONCIERGE_REALTIME_API_KEY", "rt-abc-123")

    assert Settings().realtime_api_key == "rt-abc-123"


def test_a_bogus_unbound_env_name_appears_nowhere_on_settings(monkeypatch) -> None:
    """T-038 control: an env name no field reads must have zero effect anywhere on Settings —
    demonstrating the binding check above is not vacuously true for any CONCIERGE_-prefixed name."""
    monkeypatch.setenv("CONCIERGE_REALTIME_BOGUS_UNBOUND_NAME", "should-not-appear-anywhere")

    settings = Settings()

    assert "should-not-appear-anywhere" not in settings.model_dump().values()


def test_realtime_base_url_and_model_id_are_config_driven(monkeypatch) -> None:
    """The base URL and model id fields are likewise real, settable fields (not hardcoded)."""
    monkeypatch.delenv("CONCIERGE_REALTIME_BASE_URL", raising=False)
    monkeypatch.delenv("CONCIERGE_REALTIME_MODEL", raising=False)
    assert Settings().realtime_base_url == ""
    assert Settings().realtime_model == "gpt-realtime-2.1"

    monkeypatch.setenv("CONCIERGE_REALTIME_BASE_URL", "https://example.test/v1/realtime")
    monkeypatch.setenv("CONCIERGE_REALTIME_MODEL", "gpt-realtime-9.9")
    settings = Settings()
    assert settings.realtime_base_url == "https://example.test/v1/realtime"
    assert settings.realtime_model == "gpt-realtime-9.9"


# --- Pipeline-selection flag (FR-002): removed with the cascade, 2026-10-12 ----------------------


@pytest.mark.parametrize("stale", ["true", "false"])
def test_the_pipeline_selection_flag_is_gone(monkeypatch, stale: str) -> None:
    """FR-002's ``voice_realtime_enabled`` selected between the cascade and realtime; with the
    cascade (ADR-0012) removed there is nothing to select. No field binds the name, so a value
    left in a deployed task definition starts the service unchanged. The full removal guard —
    with its positive control — is ``test_elevenlabs_stays_removed.py``."""
    monkeypatch.setenv("CONCIERGE_VOICE_REALTIME_ENABLED", stale)

    assert "voice_realtime_enabled" not in Settings.model_fields
    assert not hasattr(Settings(), "voice_realtime_enabled")


# --- Caller transcription: English, with context that cannot prime a consent ---------------------


def test_realtime_input_transcription_defaults_to_english(monkeypatch) -> None:
    monkeypatch.delenv("CONCIERGE_VOICE_REALTIME_INPUT_TRANSCRIPTION_LANGUAGE", raising=False)

    assert Settings().voice_realtime_input_transcription_language == "en"


def test_blank_realtime_input_transcription_language_and_prompt_read_as_unset(monkeypatch) -> None:
    monkeypatch.setenv("CONCIERGE_VOICE_REALTIME_INPUT_TRANSCRIPTION_LANGUAGE", "")
    monkeypatch.setenv("CONCIERGE_VOICE_REALTIME_INPUT_TRANSCRIPTION_PROMPT", " ")

    settings = Settings()

    assert settings.voice_realtime_input_transcription_language is None
    assert settings.voice_realtime_input_transcription_prompt is None


def test_realtime_input_transcription_prompt_is_the_brand_word_by_default(monkeypatch) -> None:
    """The transcription model does not know "Squoot": on dev (2026-10-27) "Hey Squoot" came
    back as "He is gut.". The prompt names the word and nothing else: the old 191-character prompt
    came back as the caller's words (2026-10-14). A deployment can change it, or send none."""
    monkeypatch.delenv("CONCIERGE_VOICE_REALTIME_INPUT_TRANSCRIPTION_PROMPT", raising=False)

    assert Settings().voice_realtime_input_transcription_prompt == "Squoot"

    monkeypatch.setenv("CONCIERGE_VOICE_REALTIME_INPUT_TRANSCRIPTION_PROMPT", "Salon bookings.")
    assert Settings().voice_realtime_input_transcription_prompt == "Salon bookings."

    monkeypatch.setenv("CONCIERGE_VOICE_REALTIME_INPUT_TRANSCRIPTION_PROMPT", "")
    assert Settings().voice_realtime_input_transcription_prompt is None


def test_the_default_transcription_prompt_names_no_word_the_gate_takes_as_a_yes(
    monkeypatch,
) -> None:
    """The transcript is what submit_gate_answer sends the gate: a prompt echoed on a noisy press
    must never read as a consent."""
    from concierge.brain.graph import _AFFIRMATIVE

    monkeypatch.delenv("CONCIERGE_VOICE_REALTIME_INPUT_TRANSCRIPTION_PROMPT", raising=False)
    prompt = (Settings().voice_realtime_input_transcription_prompt or "").lower()

    assert prompt
    assert not any(word in prompt.split() for word in _AFFIRMATIVE)
