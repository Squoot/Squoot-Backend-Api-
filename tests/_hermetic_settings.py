"""A test process reads its settings from nowhere but the test itself.

``Settings`` takes a value from the first of four places that has one: the call's arguments, the
process environment, a ``.env`` in the working directory, then its defaults
(``concierge.config.Settings``). The middle two belong to the developer's machine. So a local
``.env`` routing both tiers to DeepSeek failed nine tests that pass in CI, which has no ``.env``,
and the same names in the shell fail them too.

Under pytest both sources are closed: every test sees the defaults plus exactly what it sets itself
(``monkeypatch.setenv``, ``Settings(...)``). This is the only override and it is the test layer's:
``src/concierge/config`` is unchanged, and a service still reads its ``.env`` and its environment.
``tests/unit/test_hermetic_settings.py`` proves each half against its control.
"""

from __future__ import annotations

import os
from collections.abc import MutableMapping

from concierge.config import Settings

#: The dotenv file a service reads, as ``Settings`` declares it. Read as this module is first
#: imported, before ``make_hermetic`` has run in the process, so a test can put the production
#: value back for one call and watch the file being read.
PRODUCTION_ENV_FILE = Settings.model_config["env_file"]

#: The prefix of every variable ``Settings`` reads, taken from the class so the two cannot drift.
_SETTING_PREFIX = str(Settings.model_config["env_prefix"]).upper()

#: The variables that carry a vendor SDK's own name instead of the prefix (``alias=`` on a field).
_ALIASES = frozenset(
    field.alias.upper() for field in Settings.model_fields.values() if isinstance(field.alias, str)
)

#: The suite's own opt-ins, which a developer sets on purpose to run a live tier against a real
#: backend: ``CONCIERGE_TEST_WRITES=1``, a caller token, a backend URL (``CONVENTIONS.md``). They
#: decide WHICH tests run. They are read straight from the environment, never by ``Settings``, so
#: they are the one thing a test may still be handed from outside.
_OPT_IN_PREFIX = "CONCIERGE_TEST_"


def is_setting(name: str) -> bool:
    """Whether ``Settings`` could read the environment variable ``name``.

    Case-blind, because pydantic-settings matches names without one: ``concierge_log_level`` sets
    ``log_level`` just as ``CONCIERGE_LOG_LEVEL`` does. A variable under the prefix that no field
    reads today counts as well, since one may read it tomorrow. The suite's opt-ins do not.
    """
    upper = name.upper()
    if upper.startswith(_SETTING_PREFIX):
        return not upper.startswith(_OPT_IN_PREFIX)
    return upper in _ALIASES


def make_hermetic(environ: MutableMapping[str, str] | None = None) -> list[str]:
    """Close both sources — the dotenv file, and the setting variables in ``environ`` — and return
    the names removed. ``environ`` defaults to the process environment; a test hands in a copy.

    Idempotent. A call that names its own file (``Settings(_env_file=...)``) still reads it: a test
    proving a ``.env`` is read passes its own.
    """
    Settings.model_config["env_file"] = None
    environ = os.environ if environ is None else environ
    removed = [name for name in environ if is_setting(name)]
    for name in removed:
        del environ[name]
    return removed
