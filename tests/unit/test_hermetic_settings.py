"""No test reads a setting from the developer's machine: neither the repo's ``.env`` nor a
``CONCIERGE_`` variable in the shell (``tests/_hermetic_settings.py``).

The bug this holds shut: with a local ``.env`` routing both tiers to DeepSeek, nine tests across
``test_model_endpoint.py``, ``test_claude_cli_model.py`` and ``test_token_usage_attribution.py``
failed on the developer's machine and passed in CI, which has no ``.env``. Nothing here reaches the
network or runs a model.

Every test pairs an outcome with its control, so a pass never means "the hostile input reached
nothing". The suite-wide part (``tests/conftest.py::pytest_configure``) has already cleaned the
process these tests run in, so the last one starts further test processes and runs
``test_a_test_sees_the_default_settings`` there: once per source without the hook, where each
alone must defeat it, and once with the hook, where neither may.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from concierge.config import ModelTier, Settings
from tests._hermetic_settings import PRODUCTION_ENV_FILE, is_setting, make_hermetic

#: The ``.env`` that failed nine tests: both tiers on DeepSeek, with a key that completes the provider.
DEEPSEEK_DOTENV = (
    "CONCIERGE_MODEL_PROVIDER_FAST=deepseek\n"
    "CONCIERGE_MODEL_PROVIDER_DEEP=deepseek\n"
    "CONCIERGE_DEEPSEEK_API_KEY=x\n"
)

#: The same three, as the shell would carry them.
DEEPSEEK_SHELL = dict(line.split("=", maxsplit=1) for line in DEEPSEEK_DOTENV.splitlines())

#: A hostile ``.env``: those three, and one plain setting that moves off its default.
HOSTILE_DOTENV = DEEPSEEK_DOTENV + "CONCIERGE_LOG_LEVEL=DEBUG\n"

PROBE = "test_a_test_sees_the_default_settings"

#: Both sources as this module found them while pytest was importing it, which no fixture has run
#: yet. Closed, they are ``(None, [])``.
AT_IMPORT = (
    Settings.model_config["env_file"],
    [name for name in os.environ if is_setting(name)],
)


def _readable_names() -> set[str]:
    """Every variable ``Settings`` reads, derived here from the class rather than shared with the
    scrub: the prefixed name of each field (``populate_by_name`` leaves it bound beside an alias),
    each alias, and the lower-case spelling of one of them."""
    prefix = Settings.model_config["env_prefix"]
    names = {prefix + field.upper() for field in Settings.model_fields}
    names |= {field.alias for field in Settings.model_fields.values() if field.alias}
    names.add("concierge_log_level")
    return names


def test_the_sources_were_closed_before_this_module_was_imported() -> None:
    """The hook has to be a hook and not a fixture: ``concierge.api`` and the transport runner read
    the settings while a test module is importing them. Observed at import, above, because by the
    time any test runs a fixture would have closed them too and this could not tell the two apart.
    """
    assert AT_IMPORT == (None, [])


def test_a_test_sees_the_default_settings() -> None:
    """Also the probe ``test_a_hostile_shell_and_dotenv_cannot_reach_a_test`` runs in fresh test
    processes. It names settings its hostile inputs set to something else, and none that another
    test writes straight into ``os.environ`` (the Redis tier's ``CONCIERGE_REDIS_URL``)."""
    settings = Settings()

    assert (settings.env, settings.log_level, settings.bedrock_endpoint) == (
        "dev",
        "INFO",
        "runtime",
    )
    assert (settings.model_provider_fast, settings.model_provider_deep) == ("", "")
    assert (settings.deepseek_api_key, settings.langfuse_public_key) == ("", "")


def test_a_service_still_reads_a_dotenv_from_its_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The control for the test below, and the proof that the override is the test layer's alone:
    with the value ``Settings`` declares, a ``.env`` beside the process is read."""
    assert PRODUCTION_ENV_FILE == ".env"
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(HOSTILE_DOTENV, encoding="utf-8")
    monkeypatch.setitem(Settings.model_config, "env_file", PRODUCTION_ENV_FILE)

    assert Settings().log_level == "DEBUG"
    assert Settings().provider_for(ModelTier.FAST) == "deepseek"
    assert Settings(_env_file=None).log_level == "INFO"  # type: ignore[call-arg]


def test_under_the_suite_a_dotenv_in_the_working_directory_is_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reported bug: the same file, read by nothing."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(HOSTILE_DOTENV, encoding="utf-8")

    assert Settings.model_config["env_file"] is None
    settings = Settings()
    assert settings.log_level == "INFO"
    assert (
        settings.provider_for(ModelTier.FAST) == settings.provider_for(ModelTier.DEEP) == "default"
    )
    assert settings.configured_providers == ("default",)


def test_the_shell_is_scrubbed_of_exactly_what_settings_can_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Control first: the variables of the bug do reach ``Settings`` from the shell. Then what the
    scrub takes from a copy of a hostile environment: every variable ``Settings`` can read, in
    either case, and nothing else — not the suite's opt-ins, not the rest of the shell."""
    for name, value in DEEPSEEK_SHELL.items():
        monkeypatch.setenv(name, value)
    assert Settings().provider_for(ModelTier.FAST) == "deepseek", (
        "control: the shell reaches Settings"
    )

    hostile = _readable_names()
    environ = dict.fromkeys(hostile, "hostile")
    kept = {
        "CONCIERGE_TEST_WRITES": "1",
        "concierge_test_backend_base_url": "https://backend.test",
        "PATH": "/usr/bin",
        "HOME": "/home/caller",
    }
    environ.update(kept)

    removed = make_hermetic(environ)

    assert set(removed) == hostile
    assert environ == kept
    assert not is_setting("CONCIERGE_TEST_WRITES")
    # An opt-in could only ever hide a setting if a field's own name began with ``test_``.
    prefix = Settings.model_config["env_prefix"]
    assert [
        name for name in Settings.model_fields if (prefix + name).startswith("CONCIERGE_TEST_")
    ] == []


def _start_a_test_process(
    cwd: Path, environ: dict[str, str], *options: str
) -> subprocess.CompletedProcess[str]:
    """A second pytest, started in ``cwd``, that runs only the probe of this module."""
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            *options,
            f"{Path(__file__).resolve()}::{PROBE}",
        ],
        cwd=cwd,
        env=environ,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _assert_finished(result: subprocess.CompletedProcess[str], outcome: str) -> None:
    """The probe ran exactly once and ended as ``outcome`` says ("1 passed", "1 failed") — not a
    usage error, not a collection error, not a crash."""
    assert re.search(rf"(?m)^{outcome} in ", result.stdout), result.stdout + result.stderr
    assert result.returncode == (0 if outcome == "1 passed" else 1), result.stdout + result.stderr


def test_a_hostile_shell_and_dotenv_cannot_reach_a_test(tmp_path: Path) -> None:
    """The hook through a real start-up, each source on its own first.

    ``--noconftest`` is the same start-up without the hook. There the shell alone defeats the
    probe, then the ``.env`` alone does: the inputs handed over are the hostile ones meant, so the
    pass with the hook — against both at once — is not an empty scenario passing.
    """
    # The shell as the hook leaves it. Filtering, not copying: the Redis tier, which runs before
    # this one, leaves its CONCIERGE_REDIS_URL behind when it has a Redis to talk to.
    clean = {name: value for name, value in os.environ.items() if not is_setting(name)}
    hostile = {**clean, **dict.fromkeys(_readable_names(), "hostile")}

    dotenv = tmp_path / ".env"
    dotenv.write_text("", encoding="utf-8")
    without_the_hook = _start_a_test_process(tmp_path, hostile, "--noconftest")
    _assert_finished(without_the_hook, "1 failed")

    dotenv.write_text(HOSTILE_DOTENV, encoding="utf-8")
    without_the_hook = _start_a_test_process(tmp_path, clean, "--noconftest")
    _assert_finished(without_the_hook, "1 failed")

    with_the_hook = _start_a_test_process(tmp_path, hostile)
    _assert_finished(with_the_hook, "1 passed")
