"""ElevenLabs and the STT/TTS cascade are removed and stay removed (2026-10-12).

Voice runs on OpenAI Realtime (``realtime_stages``, ADR-0014) and nothing else: the cascade of
ADR-0012 (ElevenLabs Scribe v2 Realtime STT -> the brain -> ElevenLabs Flash TTS), its stage
builder and its flag are gone. These guard the removal, mirroring ``test_deepgram_stays_removed.py``:

- nothing under ``src/`` names ElevenLabs — no ``pipecat.services.elevenlabs`` import, static or
  dynamic, and no config field — checked over every module, including ones no test constructs;
- the real realtime assembly never imports ``pipecat.services.elevenlabs`` at runtime either, and
  the pipeline module exports no second stage builder;
- the ``elevenlabs`` Pipecat extra is gone from ``pyproject.toml`` and the lockfile;
- the env names only the cascade read — the ElevenLabs keys, ``CONCIERGE_VOICE_REALTIME_ENABLED``
  and the cascade's tuning knobs — still injected by any task definition deployed before the
  Terraform removal lands, are ignored by ``Settings``, never a startup crash. Each of those tests
  carries a positive control proving the stale values really reached ``Settings``' sources, so "it
  didn't crash" can't pass merely because the injection never happened.

This is the one file under ``src/``/``tests/`` that is meant to name ElevenLabs as a vendor.
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from pydantic_settings import SettingsConfigDict

from concierge.config import Settings, get_settings

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"

# Every env name a Settings field bound only for the cascade, and a value each would have held.
STALE_ENV = {
    "CONCIERGE_ELEVENLABS_API_KEY": "sk_stale",
    "CONCIERGE_ELEVENLABS_VOICE_ID": "voice_stale",
    "CONCIERGE_ELEVENLABS_MODEL": "eleven_flash_v2_5",
    "CONCIERGE_VOICE_REALTIME_ENABLED": "false",
    "CONCIERGE_VOICE_MAX_SPOKEN_SENTENCES": "2",
    "CONCIERGE_VOICE_TURN_STOP_TIMEOUT_SECONDS": "0.15",
    "CONCIERGE_VOICE_HOLDING_ACK_AFTER_SECONDS": "1.5",
    "CONCIERGE_VOICE_HOLDING_ACK_PHRASES": "One moment.",
    "CONCIERGE_VOICE_LONG_WAIT_ACK_AFTER_SECONDS": "30",
    "CONCIERGE_VOICE_LONG_WAIT_ACK_PHRASES": "Still on it.",
    "CONCIERGE_VOICE_TOOL_ACTIVITY_ACK_PHRASE": "Let me check.",
}
STALE_FIELDS = [name.removeprefix("CONCIERGE_").lower() for name in STALE_ENV]


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


# --- nothing in src/ imports or names ElevenLabs --------------------------------------------------


def test_no_source_module_names_elevenlabs() -> None:
    """Text-level, not import-graph: catches a static ``import``, an ``importlib`` string, and a
    resurrected ``elevenlabs_api_key`` field alike."""
    sources = list(SRC.rglob("*.py"))
    offenders = sorted(
        str(path.relative_to(SRC))
        for path in sources
        if "elevenlabs" in path.read_text(encoding="utf-8").lower()
    )
    assert sources, f"no sources found under {SRC} — the scan checked nothing"
    assert offenders == [], f"ElevenLabs is back in src/: {offenders}"


def test_no_build_or_run_file_names_elevenlabs() -> None:
    """The image, the host-run script and the env template ship no ElevenLabs name either: a key
    left in ``.env.example`` is a key someone copies into a real ``.env``."""
    files = [ROOT / "Dockerfile", ROOT / ".env.example", *sorted((ROOT / "scripts").glob("*"))]
    checked = [path for path in files if path.is_file()]
    offenders = [
        str(path.relative_to(ROOT))
        for path in checked
        if "elevenlabs" in path.read_text(encoding="utf-8").lower()
    ]
    assert len(checked) >= 3, f"checked only {checked}: the scan proves too little"
    assert offenders == [], f"ElevenLabs is back in: {offenders}"


async def test_the_real_realtime_assembly_never_imports_the_elevenlabs_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Through the real ``realtime_stages``, not a hand-built stage list (only the vendor
    WebSocket probe is patched)."""
    pytest.importorskip("aiortc")
    from .test_transport_pipeline import _realtime_stages

    for name in [m for m in sys.modules if m.startswith("pipecat.services.elevenlabs")]:
        sys.modules.pop(name)

    stages = await _realtime_stages(monkeypatch)

    assert stages.realtime_llm is not None
    imported = [m for m in sys.modules if m.startswith("pipecat.services.elevenlabs")]
    assert imported == [], f"realtime_stages imported {imported}"


def test_the_pipeline_module_has_no_second_stage_builder() -> None:
    import concierge.transport.pipeline as pipeline_module

    assert callable(pipeline_module.realtime_stages), "control: the probe reads the module"
    assert not hasattr(pipeline_module, "default_stages")


# --- the elevenlabs extra is gone -------------------------------------------------------------------


def test_the_voice_extra_installs_pipecat_without_elevenlabs() -> None:
    """``webrtc`` and ``silero`` are what the realtime path runs on; ``elevenlabs`` installed the
    cascade's vendor SDK and nothing else."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    voice = pyproject["project"]["optional-dependencies"]["voice"]
    (pipecat,) = [req for req in voice if req.startswith("pipecat-ai")]
    match = re.match(r"pipecat-ai\[([^\]]*)\]", pipecat)

    assert match, f"control: the voice extra no longer pins pipecat-ai extras ({pipecat!r})"
    extras = {extra.strip() for extra in match.group(1).split(",")}
    assert extras == {"webrtc", "silero"}


def test_the_lockfile_resolves_no_elevenlabs_extra() -> None:
    """The image installs from ``uv.lock`` (``--frozen``), so a stale lock would still ship it."""
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")

    assert 'name = "pipecat-ai"' in lock, "control: this is the lockfile that pins Pipecat"
    assert "elevenlabs" not in lock


# --- stale cascade env names are ignored, never a startup crash ---------------------------------


class _SettingsThatStillReadsTheCascade(Settings):
    """Positive control: the same sources with the old fields declared. If this does not pick the
    stale values up, the injection never reached ``Settings`` and the "ignored" tests prove
    nothing. Typed as ``str`` so every stale value parses as given."""

    elevenlabs_api_key: str = ""
    elevenlabs_voice_id: str = ""
    elevenlabs_model: str = ""
    voice_realtime_enabled: str = ""
    voice_max_spoken_sentences: str = ""
    voice_turn_stop_timeout_seconds: str = ""
    voice_holding_ack_after_seconds: str = ""
    voice_holding_ack_phrases: str = ""
    voice_long_wait_ack_after_seconds: str = ""
    voice_long_wait_ack_phrases: str = ""
    voice_tool_activity_ack_phrase: str = ""


def _assert_the_stale_values_reached_settings() -> None:
    control = _SettingsThatStillReadsTheCascade()
    assert {field: getattr(control, field) for field in STALE_FIELDS} == dict(
        zip(STALE_FIELDS, STALE_ENV.values(), strict=True)
    )


def _set_production_voice_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Everything the deployed voice task definition supplies after the removal."""
    monkeypatch.setenv("CONCIERGE_ENV", "production")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "us.anthropic.claude-x")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_DEEP", "us.anthropic.claude-x")
    monkeypatch.setenv("CONCIERGE_REDIS_URL", "redis://x:6379")
    monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
    monkeypatch.setenv("CONCIERGE_REALTIME_API_KEY", "sk-realtime-x")
    monkeypatch.setenv("CONCIERGE_BRAIN_BASE_URL", "http://svc-agents.local:8080")
    monkeypatch.setenv("CONCIERGE_VOICE_PERMISSION_SECRET", "shared-with-squoot-be")


def test_settings_has_no_cascade_field() -> None:
    assert "realtime_api_key" in Settings.model_fields, "control: the probe reads the real model"
    assert [field for field in STALE_FIELDS if field in Settings.model_fields] == []


def test_settings_ignores_the_stale_cascade_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """The deployed task definition still injects them until the Terraform removal lands."""
    for name, value in STALE_ENV.items():
        monkeypatch.setenv(name, value)

    settings = Settings()  # must not raise

    assert [field for field in STALE_FIELDS if hasattr(settings, field)] == []
    assert "sk_stale" not in settings.model_dump().values()
    _assert_the_stale_values_reached_settings()


def test_production_voice_settings_start_with_the_stale_cascade_env_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exact shape of the deployed voice service: production-like, voice on, every required key
    present, plus the stale ones. The fail-fast validator must neither demand nor choke on them."""
    _set_production_voice_env(monkeypatch)
    for name, value in STALE_ENV.items():
        monkeypatch.setenv(name, value)

    settings = Settings()  # must not raise

    assert settings.is_production_like
    assert settings.voice_enabled
    assert [field for field in STALE_FIELDS if hasattr(settings, field)] == []
    _assert_the_stale_values_reached_settings()


def test_production_voice_settings_do_not_require_an_elevenlabs_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the stale names absent entirely, the production voice config still validates."""
    _set_production_voice_env(monkeypatch)
    for name in STALE_ENV:
        monkeypatch.delenv(name, raising=False)

    Settings()  # must not raise


def test_production_voice_settings_require_the_realtime_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Realtime is the only pipeline, so its vendor key is what a voice service cannot start
    without — the requirement ElevenLabs' keys used to carry."""
    _set_production_voice_env(monkeypatch)
    monkeypatch.delenv("CONCIERGE_REALTIME_API_KEY")

    with pytest.raises(ValueError, match="CONCIERGE_REALTIME_API_KEY"):
        Settings()


def test_settings_ignores_stale_cascade_keys_in_a_dotenv_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A developer's ``.env`` may still carry them. Unlike an env var, an unknown ``.env`` entry
    is only tolerated because ``model_config`` says ``extra="ignore"`` — so the control here is a
    ``forbid`` twin that must reject the very same file."""
    for name in STALE_ENV:
        monkeypatch.delenv(name, raising=False)
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "".join(f"{name}={value}\n" for name, value in STALE_ENV.items()), encoding="utf-8"
    )

    settings = Settings(_env_file=dotenv)  # type: ignore[call-arg]  # must not raise

    assert [field for field in STALE_FIELDS if hasattr(settings, field)] == []

    class _Strict(Settings):
        model_config: Any = SettingsConfigDict(extra="forbid")

    with pytest.raises(ValidationError):
        _Strict(_env_file=dotenv)  # type: ignore[call-arg]
