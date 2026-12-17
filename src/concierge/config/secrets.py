"""Cold-start secrets loader for the Lambda worker (concierge-agent-parity T2.13, finding F15).

ECS resolves a task's ``secrets[]`` into environment variables before the process starts; Lambda
has no such mechanism. So the worker reads the agents-config secret itself, once per instance,
and exports its keys into ``os.environ`` BEFORE ``get_settings()`` is first built. From then on
``Settings`` reads them exactly as it does on ECS: one config model, no second code path.

- **Which secret.** ``CONCIERGE_AGENTS_CONFIG_SECRET_ARN`` (the name ``companions/iac.md`` gives
  the Lambda's environment). It is read straight from the environment, because this runs before
  ``Settings`` exists; the ``Settings.agents_config_secret_arn`` field binds the same name so it is
  documented where CONVENTIONS.md says every env var must be. Unset or empty: a no-op, so nothing
  changes anywhere but a Lambda that names a secret.
- **Key names.** Each JSON key becomes the env var of the same name, except where svc_agents'
  ``secret_arns`` map renames one (``squoot_IaC/envs/dev/main.tf``): ``DEEPSEEK_API_KEY`` is stored
  under that bare JSON name but read as ``CONCIERGE_DEEPSEEK_API_KEY``. Keep ``ENV_NAME_FOR_KEY`` in
  step with that map.
- **Precedence.** A variable already set in the function's environment wins over the blob, so
  per-function config (``CONCIERGE_WORKER_ENABLED``, the kill switch) is never shadowed by a shared
  secret.
- **Never logs a value.** Only key names are logged; errors name the key or the exception type,
  never the payload, and JSON errors are raised ``from None`` so the document is not chained in.
- **Fail fast.** A secret that is named but cannot be read or parsed raises ``SecretsLoadError``,
  so the instance never runs half-configured; SQS redelivers the message to a later instance.

Not covered: ``CONCIERGE_VOICE_SERVICE_SECRET``, which svc_agents reads from the *voice_config*
secret, not agents-config. The worker needs it only for history writes, which a background run
does not make; add a second ARN here if that changes.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable, MutableMapping

from concierge.config import get_settings

logger = logging.getLogger(__name__)

SECRET_ARN_ENV = "CONCIERGE_AGENTS_CONFIG_SECRET_ARN"

# JSON key in the agents-config blob -> env var svc_agents' secret_arns map exposes it as. Every key
# not listed here is exported under its own name.
ENV_NAME_FOR_KEY: dict[str, str] = {"DEEPSEEK_API_KEY": "CONCIERGE_DEEPSEEK_API_KEY"}

_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# ARN -> SecretString. The real one calls Secrets Manager; tests inject a fake.
SecretFetcher = Callable[[str], str]


class SecretsLoadError(RuntimeError):
    """The named secret could not be read or is not a flat JSON object of strings."""


def secretsmanager_fetcher() -> SecretFetcher:
    """A fetcher backed by boto3 Secrets Manager (region from the Lambda's own environment)."""
    import boto3  # type: ignore[import-untyped]

    client = boto3.client("secretsmanager")

    def fetch(arn: str) -> str:
        response = client.get_secret_value(SecretId=arn)
        value = response.get("SecretString")
        if not isinstance(value, str):
            raise SecretsLoadError("the agents config secret has no SecretString")
        return value

    return fetch


def load_secrets_into_env(
    *,
    fetch: SecretFetcher | None = None,
    environ: MutableMapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Export the agents-config secret into the environment. Returns the env names exported.

    A no-op returning ``()`` when ``CONCIERGE_AGENTS_CONFIG_SECRET_ARN`` is unset. Call once per
    instance, before the first ``get_settings()``; the settings cache is cleared afterwards in case
    something built it earlier.
    """
    env = os.environ if environ is None else environ
    arn = env.get(SECRET_ARN_ENV, "").strip()
    if not arn:
        return ()
    fetcher = fetch if fetch is not None else secretsmanager_fetcher()
    try:
        raw = fetcher(arn)
    except SecretsLoadError:
        raise
    except Exception as exc:
        raise SecretsLoadError(
            f"could not read the agents config secret ({type(exc).__name__})"
        ) from exc
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        raise SecretsLoadError("the agents config secret is not JSON") from None
    if not isinstance(data, dict):
        raise SecretsLoadError("the agents config secret is not a JSON object")

    # Validate every key before exporting any, so a bad blob never leaves a half-loaded env.
    pairs: list[tuple[str, str]] = []
    for key, value in data.items():
        if not isinstance(value, str):
            raise SecretsLoadError(f"agents config key {key!r} is not a string")
        name: str = ENV_NAME_FOR_KEY.get(str(key), str(key))
        if not _ENV_NAME.fullmatch(name):
            raise SecretsLoadError(f"agents config key {key!r} is not a valid env var name")
        pairs.append((name, value))

    exported: list[str] = []
    kept: list[str] = []
    for name, value in pairs:
        if env.get(name):
            kept.append(name)
            continue
        env[name] = value
        exported.append(name)
    get_settings.cache_clear()
    logger.info(
        "secrets: loaded agents config exported=%s kept_from_env=%s",
        ",".join(sorted(exported)) or "-",
        ",".join(sorted(kept)) or "-",
    )
    return tuple(exported)
