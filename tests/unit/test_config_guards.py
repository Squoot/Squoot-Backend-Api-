"""Startup guards that must fire before the process accepts traffic, not per-request."""

from __future__ import annotations

import pytest

from concierge.api.auth import UnverifiedAuthInProductionError, refuse_unverified_auth_in_production
from concierge.api.verifier import get_verifier
from concierge.config import (
    DEFAULT_CONVERSATION_TTL_MINUTES,
    Settings,
    get_settings,
)


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    # The verifier singleton is derived from settings, so clearing one without the other would
    # carry a previous test's configuration into this one.
    get_settings.cache_clear()
    get_verifier.cache_clear()
    yield
    get_settings.cache_clear()
    get_verifier.cache_clear()


def test_refuses_unverified_auth_outside_dev(monkeypatch) -> None:
    """With no delegation secret the dev verifier is selected — it must never serve production.

    The guard asks the verifier whether it checks signatures; ``CONCIERGE_ENV`` only decides
    whether that answer is allowed to be "no". See ``tests/unit/test_auth.py`` for the full matrix.
    """
    monkeypatch.setenv("CONCIERGE_ENV", "production")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "us.anthropic.claude-x")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_DEEP", "us.anthropic.claude-x")
    monkeypatch.setenv("CONCIERGE_REDIS_URL", "redis://x:6379")
    monkeypatch.delenv("CONCIERGE_DELEGATION_TOKEN_SECRET", raising=False)
    get_settings.cache_clear()
    get_verifier.cache_clear()

    with pytest.raises(UnverifiedAuthInProductionError, match="refusing to start"):
        refuse_unverified_auth_in_production()


def test_allows_unverified_auth_in_dev(monkeypatch) -> None:
    monkeypatch.setenv("CONCIERGE_ENV", "dev")
    monkeypatch.delenv("CONCIERGE_DELEGATION_TOKEN_SECRET", raising=False)
    get_settings.cache_clear()
    get_verifier.cache_clear()

    refuse_unverified_auth_in_production()  # must not raise


# --- Trace masking (FR-004, FR-005, INV-003; TC-005, TC-006, TC-017) -----------------------------


def test_masking_defaults_on_with_no_setting_provided(monkeypatch) -> None:
    """TC-005/FR-004: an unconfigured environment must mask."""
    monkeypatch.delenv("CONCIERGE_TRACE_MASKING_ENABLED", raising=False)

    assert Settings(_env_file=None).trace_masking_enabled is True


def test_masking_stays_on_when_unrelated_settings_vary(monkeypatch) -> None:
    """TC-006/FR-005: only the dedicated setting may disable masking — env, log_level, and the
    Langfuse keys must never affect it as a side effect (Assumption A3). Nor may turning the
    conversation log on (FR-018): it is a separate sink, not a reason to unmask the trace."""
    monkeypatch.delenv("CONCIERGE_TRACE_MASKING_ENABLED", raising=False)
    monkeypatch.setenv("CONCIERGE_CONVERSATION_LOG_GROUP", "/squoot-dev/concierge/conversations")
    monkeypatch.setenv("CONCIERGE_ENV", "production")
    monkeypatch.setenv("CONCIERGE_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "us.anthropic.claude-x")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_DEEP", "us.anthropic.claude-x")
    monkeypatch.setenv("CONCIERGE_REDIS_URL", "redis://x:6379")

    assert Settings(_env_file=None).trace_masking_enabled is True


def test_masking_disables_only_on_explicit_opt_out(monkeypatch) -> None:
    """The one deliberate way to disable masking — proves the control has two reachable states."""
    monkeypatch.setenv("CONCIERGE_TRACE_MASKING_ENABLED", "false")

    assert Settings(_env_file=None).trace_masking_enabled is False


@pytest.mark.parametrize("raw_value", ["", "not-a-bool", "maybe", "2", "  "])
def test_masking_resolves_masked_for_absent_empty_and_malformed(monkeypatch, raw_value) -> None:
    """TC-017/INV-003: absent, empty, AND malformed values all yield the protective outcome.

    Must not raise (a crash-on-malformed-input posture would fail this just as much as
    resolving to unmasked would) and must not coerce to off.
    """
    monkeypatch.setenv("CONCIERGE_TRACE_MASKING_ENABLED", raw_value)

    assert Settings(_env_file=None).trace_masking_enabled is True


def test_masking_absent_env_var_resolves_masked(monkeypatch) -> None:
    """TC-017/INV-003, the "absent" case specifically (no env var set at all)."""
    monkeypatch.delenv("CONCIERGE_TRACE_MASKING_ENABLED", raising=False)

    assert Settings(_env_file=None, trace_masking_enabled=None).trace_masking_enabled is True  # type: ignore[arg-type]


# --- Conversation TTL (FR-009, INV-003; TC-010, TC-017) -------------------------------------------


def test_the_default_ttl_is_the_24h_window_the_spec_assumed() -> None:
    """A4 pinned in one place, so the tests below assert "bounded and applied", not a literal.

    FR-011 rides on this margin: the confirmation hold is ~5 minutes, so 24h outlives a pending
    gate by a wide margin. Changing this number is a deliberate act that should fail here first.
    """
    assert DEFAULT_CONVERSATION_TTL_MINUTES == 1440


def test_conversation_ttl_defaults_to_bounded_value_when_unset(monkeypatch) -> None:
    """TC-010/FR-009: no expiry configured -> bounded default, never unlimited."""
    monkeypatch.delenv("CONCIERGE_CONVERSATION_TTL_MINUTES", raising=False)

    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.conversation_ttl_minutes == DEFAULT_CONVERSATION_TTL_MINUTES
    assert settings.conversation_ttl_minutes > 0


@pytest.mark.parametrize("raw_value", ["", "not-a-number", "0", "-5", "  "])
def test_conversation_ttl_resolves_bounded_default_for_empty_and_malformed(
    monkeypatch, raw_value
) -> None:
    """TC-017/INV-003: empty and malformed values fall back to the bounded default, including
    values that parse but describe unlimited/invalid retention (0, negative)."""
    monkeypatch.setenv("CONCIERGE_CONVERSATION_TTL_MINUTES", raw_value)

    assert Settings(_env_file=None).conversation_ttl_minutes == DEFAULT_CONVERSATION_TTL_MINUTES


def test_conversation_ttl_absent_resolves_bounded_default(monkeypatch) -> None:
    """TC-017/INV-003, the "absent" case specifically (no env var set at all)."""
    monkeypatch.delenv("CONCIERGE_CONVERSATION_TTL_MINUTES", raising=False)

    assert (
        Settings(_env_file=None, conversation_ttl_minutes=None).conversation_ttl_minutes
        == DEFAULT_CONVERSATION_TTL_MINUTES
    )  # type: ignore[arg-type]


def test_conversation_ttl_honors_a_valid_explicit_value(monkeypatch) -> None:
    """A well-formed override is respected — proves the field isn't hardcoded to the default."""
    monkeypatch.setenv("CONCIERGE_CONVERSATION_TTL_MINUTES", "60")

    assert Settings(_env_file=None).conversation_ttl_minutes == 60
