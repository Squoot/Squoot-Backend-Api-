"""Deepgram is removed and stays removed (2026-09-30).

Voice runs on OpenAI Realtime (``realtime_stages``), the only pipeline since the STT/TTS cascade
(ADR-0012) was removed on 2026-10-12 (``test_elevenlabs_stays_removed.py``), with no STT fallback
vendor. These guard the removal:

- nothing under ``src/`` names Deepgram — no ``pipecat.services.deepgram`` import, static or
  dynamic, and no config field — checked over every module, including ones no test constructs;
- the real realtime assembly never imports ``pipecat.services.deepgram`` at runtime either;
- a stale ``CONCIERGE_DEEPGRAM_API_KEY`` — still injected by any task definition deployed before
  the Terraform removal lands — is ignored by ``Settings``, never a startup crash. Each of those
  tests carries a positive control proving the stale value really reached ``Settings``' sources, so
  "it didn't crash" can't pass merely because the injection never happened.

This is the one file under ``src/``/``tests/`` that is meant to mention Deepgram at all.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from pydantic_settings import SettingsConfigDict

from concierge.config import Settings, get_settings

SRC = Path(__file__).resolve().parents[2] / "src"
STALE_ENV = "CONCIERGE_DEEPGRAM_API_KEY"


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


# --- nothing in src/ imports or names Deepgram -----------------------------------------------


def test_no_source_module_names_deepgram() -> None:
    """Text-level, not import-graph: catches a static ``import``, an ``importlib`` string, and a
    resurrected ``deepgram_api_key`` field alike.
    """
    offenders = sorted(
        str(path.relative_to(SRC))
        for path in SRC.rglob("*.py")
        if "deepgram" in path.read_text(encoding="utf-8").lower()
    )
    assert list(SRC.rglob("*.py")), f"no sources found under {SRC} — the scan checked nothing"
    assert offenders == [], f"Deepgram is back in src/: {offenders}"


async def test_the_real_realtime_assembly_never_imports_the_deepgram_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Through the real ``realtime_stages``, not a hand-built stage list (only the vendor
    WebSocket probe is patched)."""
    pytest.importorskip("aiortc")
    from .test_transport_pipeline import _realtime_stages

    for name in [m for m in sys.modules if m.startswith("pipecat.services.deepgram")]:
        sys.modules.pop(name)

    stages = await _realtime_stages(monkeypatch)

    assert stages.realtime_llm is not None
    imported = [m for m in sys.modules if m.startswith("pipecat.services.deepgram")]
    assert imported == [], f"realtime_stages imported {imported}"


# --- a stale CONCIERGE_DEEPGRAM_API_KEY is ignored, never a startup crash ----------------------


class _SettingsThatStillReadsTheKey(Settings):
    """Positive control: the same sources with the old field declared. If this does not pick the
    stale value up, the injection never reached ``Settings`` and the "ignored" tests prove nothing.
    """

    deepgram_api_key: str = ""


def _set_production_voice_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Everything the deployed voice task definition supplies today, minus the stale key."""
    monkeypatch.setenv("CONCIERGE_ENV", "production")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "us.anthropic.claude-x")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_DEEP", "us.anthropic.claude-x")
    monkeypatch.setenv("CONCIERGE_REDIS_URL", "redis://x:6379")
    monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
    monkeypatch.setenv("CONCIERGE_REALTIME_API_KEY", "sk-realtime-x")
    monkeypatch.setenv("CONCIERGE_BRAIN_BASE_URL", "http://svc-agents.local:8080")
    monkeypatch.setenv("CONCIERGE_VOICE_PERMISSION_SECRET", "shared-with-squoot-be")


def test_settings_ignores_a_stale_deepgram_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    """The deployed task definition still injects the key until the Terraform removal lands."""
    monkeypatch.setenv(STALE_ENV, "dg_stale")

    settings = Settings()  # must not raise

    assert not hasattr(settings, "deepgram_api_key")
    assert "dg_stale" not in settings.model_dump().values()
    assert _SettingsThatStillReadsTheKey().deepgram_api_key == "dg_stale"


def test_production_voice_settings_start_with_the_stale_deepgram_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exact shape of the deployed voice service: production-like, voice on, every required key
    present, plus the stale one. The fail-fast validator must neither demand nor choke on it.
    """
    _set_production_voice_env(monkeypatch)
    monkeypatch.setenv(STALE_ENV, "dg_stale")

    settings = Settings()  # must not raise

    assert settings.is_production_like
    assert settings.voice_enabled
    assert not hasattr(settings, "deepgram_api_key")
    assert _SettingsThatStillReadsTheKey().deepgram_api_key == "dg_stale"


def test_production_voice_settings_do_not_require_a_deepgram_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the key absent entirely, the production voice config still validates."""
    _set_production_voice_env(monkeypatch)
    monkeypatch.delenv(STALE_ENV, raising=False)

    Settings()  # must not raise


def test_settings_ignores_a_stale_deepgram_key_in_a_dotenv_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A developer's ``.env`` may still carry the key. Unlike an env var, an unknown ``.env`` entry
    is only tolerated because ``model_config`` says ``extra="ignore"`` — so the control here is a
    ``forbid`` twin that must reject the very same file.
    """
    monkeypatch.delenv(STALE_ENV, raising=False)
    dotenv = tmp_path / ".env"
    dotenv.write_text(f"{STALE_ENV}=dg_stale\n", encoding="utf-8")

    settings = Settings(_env_file=dotenv)  # type: ignore[call-arg]  # must not raise

    assert not hasattr(settings, "deepgram_api_key")

    class _Strict(Settings):
        model_config: Any = SettingsConfigDict(extra="forbid")

    with pytest.raises(ValidationError):
        _Strict(_env_file=dotenv)  # type: ignore[call-arg]
