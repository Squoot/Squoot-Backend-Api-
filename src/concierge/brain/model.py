"""Bedrock model wiring — tiered models behind a thin factory (D1.3/D1.5, ADR-0010).

Kept behind a thin factory so the model is swappable and the concrete model IDs come from config.
Tools are bound here so the graph gets a tool-calling model.

Two Bedrock surfaces, selected by ``Settings.bedrock_endpoint``:

- **runtime** (default) — the bedrock-runtime **Converse API** via ``ChatBedrockConverse``: uniform
  tool-calling and streaming, prompt caching on the static prefix (the cache point is placed by
  ``prompts.py``, which owns the cacheable system + tool schemas), cross-region **inference profile
  IDs** (``us.anthropic.*``) enforced by :func:`verify_profile_id`.
- **mantle** — the bedrock-mantle endpoint's OpenAI-compatible **Chat Completions API** via
  ``ChatOpenAI``. Same models, same per-token price, a SEPARATE quota pool: on an account whose
  bedrock-runtime on-demand quotas are 0 (dev, 2026-08-20 — every model, non-adjustable, "Too many
  tokens per day" on the very first token) mantle still answers. Probed live: plain reply,
  ``stream: true`` and function tool calls all worked for ``qwen.qwen3-next-80b-a3b-instruct``.
  Authentication is a short-lived **Bedrock API key** derived locally (SigV4 presign, no network)
  from whatever AWS credentials the process already has — the ECS task role in deployment — so no
  vendor secret is stored or rotated anywhere. See :class:`_BedrockBearerAuth`.

Everything here is built once per process and kept (brain-voice-warm-path FR-005/FR-006): each
model's client, with its connection pool, and each tier's tool-bound model. The API process builds
them at startup (``api/warm_up.py``), so the first turn after a deploy finds them ready.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Generator
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit

# httpx is a hard dependency of the OpenAI SDK (itself a dependency of langchain-openai), so it is
# always importable here — unlike langchain_aws/langchain_openai, which stay local imports so the
# package imports without AWS and with either provider missing.
import httpx

from concierge.config import ModelTier, Settings, get_settings
from concierge.observability.connections import (
    async_client,
    record_runtime_connections,
    sync_client,
)

if TYPE_CHECKING:
    from langchain_core.runnables import Runnable


class ModelConfigError(Exception):
    """The configured model ID cannot work on Bedrock (ADR-0010)."""


def verify_profile_id(model_id: str, tier: ModelTier) -> None:
    """Reject a base model ID configured where an inference profile is required (ADR-0010).

    Bedrock returns an opaque HTTP 400 for on-demand base-model invocation of current Claude models.
    Catching it here turns a confusing runtime failure into a startup error naming the fix.

    Runtime endpoint only: mantle has no cross-region profiles and takes bare model IDs.
    """
    if not model_id:
        raise ModelConfigError(
            f"no Bedrock model configured for the {tier} tier — set CONCIERGE_BEDROCK_MODEL_"
            f"{tier.upper()} to a cross-region inference profile ID (e.g. us.anthropic.claude-...)"
        )
    if model_id.startswith("arn:"):
        return
    # Geographic profiles are prefixed (us./eu./apac.) or global.; a bare "anthropic.*" is a base ID.
    if model_id.startswith("anthropic."):
        raise ModelConfigError(
            f"{model_id!r} is a base model ID; Bedrock rejects on-demand invocation of current "
            f"Claude models (ADR-0010). Use a cross-region inference profile, e.g. us.{model_id}"
        )


def verify_mantle_model_id(model_id: str, tier: ModelTier) -> None:
    """The mirror check for the mantle endpoint: it serves bare model IDs and no inference
    profiles, so a ``us.``/``eu.``/``apac.``/``global.`` prefix (correct for the runtime endpoint)
    is a 404 here. Same startup-error-over-runtime-mystery principle as :func:`verify_profile_id`.
    """
    if not model_id:
        raise ModelConfigError(
            f"no Bedrock model configured for the {tier} tier — set CONCIERGE_BEDROCK_MODEL_"
            f"{tier.upper()} to a bare mantle model ID (e.g. qwen.qwen3-next-80b-a3b-instruct)"
        )
    if model_id.split(".", 1)[0] in {"us", "eu", "apac", "global", "us-gov"}:
        raise ModelConfigError(
            f"{model_id!r} is a cross-region inference profile; the mantle endpoint takes the "
            f"bare model ID instead (e.g. {model_id.split('.', 1)[1]!r})"
        )


# Refresh the bearer well inside its lifetime: generation is a local SigV4 presign (no network),
# so a short cadence costs nothing and a token is never presented near expiry.
_BEARER_TTL_SECONDS = 60 * 60
_BEARER_REFRESH_AFTER_SECONDS = 50 * 60


class _BedrockBearerAuth(httpx.Auth):
    """httpx auth hook that stamps every mantle request with a fresh short-lived Bedrock API key.

    ``ChatOpenAI`` fixes ``api_key`` at construction; a long-lived process (the agents task runs for
    days) would outlive any single token. Injecting the header per request from an httpx ``Auth``
    sidesteps that: the OpenAI SDK's own ``Authorization`` header is overwritten here on every
    send, with a token minted by ``aws_bedrock_token_generator.provide_token`` from the ambient
    AWS credential chain and cached for :data:`_BEARER_REFRESH_AFTER_SECONDS`.

    One ``auth_flow`` serves both the sync and the async client (httpx drives it either way).

    The mint resolves the AWS credential chain, which on ECS is an HTTP read of the container
    credentials endpoint, under a lock and from inside ``auth_flow``: on the event loop, blocking
    every turn on the process while it runs. Startup warm-up therefore mints the first token off
    the loop (``api/warm_up.py``, brain-voice-warm-path FR-008). The 50-minute refresh stays here,
    on the request path (A12).
    """

    def __init__(self, region: str, *, clock: Any = time.monotonic) -> None:
        self._region = region
        self._clock = clock
        self._lock = threading.Lock()
        self._token: str | None = None
        self._minted_at = 0.0

    def token(self) -> str:
        with self._lock:
            now = self._clock()
            if self._token is None or now - self._minted_at >= _BEARER_REFRESH_AFTER_SECONDS:
                self._token = self._mint()
                self._minted_at = now
            return self._token

    def _mint(self) -> str:
        from datetime import timedelta

        from aws_bedrock_token_generator import provide_token  # type: ignore[import-untyped]

        return str(
            provide_token(region=self._region, expiry=timedelta(seconds=_BEARER_TTL_SECONDS))
        )

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        request.headers["Authorization"] = f"Bearer {self.token()}"
        yield request


@lru_cache(maxsize=8)
def _mantle_chat_model(
    model_id: str, base_url: str, region: str, max_tokens: int, keepalive_seconds: float
) -> Any:
    """One ``ChatOpenAI`` (and its pooled httpx clients) per model — built once per process, not
    per turn, so connections are reused and the bearer refresh lives in one place.

    The pools keep an idle connection for ``keepalive_seconds`` (``Settings.outbound_keepalive_
    seconds``, brain-voice-warm-path FR-001), not httpx's 5 s: a press 30 s after the last one
    finds the connection the last one used."""
    from langchain_openai import ChatOpenAI
    from pydantic import SecretStr

    auth = _BedrockBearerAuth(region)
    return ChatOpenAI(
        model=model_id,
        base_url=base_url,
        # Placeholder only: the real credential is stamped per request by `auth` — but the OpenAI
        # SDK refuses to construct without *something* here.
        api_key=SecretStr("bedrock-api-key-via-sigv4"),
        max_completion_tokens=max_tokens,
        max_retries=2,
        timeout=30,
        streaming=True,
        http_client=sync_client("model", keepalive_seconds, auth=auth, timeout=30),
        http_async_client=async_client("model", keepalive_seconds, auth=auth, timeout=30),
        # Applies only to clients the SDK builds itself, and it builds none here; set so it does
        # not warn that it injected a transport it did not.
        http_socket_options=(),
    )


@lru_cache(maxsize=8)
def _openai_chat_model(
    model_id: str,
    base_url: str,
    api_key: str,
    max_tokens: int,
    reasoning_effort: str = "",
    thinking: str = "",
    *,
    keepalive_seconds: float,
) -> Any:
    """One ``ChatOpenAI`` per model for a third-party OpenAI-compatible provider.

    Same shape as :func:`_mantle_chat_model`, with the one difference that matters: a real stored
    API key instead of a per-request SigV4 bearer, so no AWS credentials are involved anywhere.
    That is what lets a laptop run the real graph against a stored-key provider while the dev
    account's bedrock-runtime quotas are 0 and Anthropic models are use-case gated.

    ``reasoning_effort`` is passed through only when set, because it is not universal: OpenAI's
    gpt-5 family accepts it and other OpenAI-compatible providers reject the field outright. See
    ``Settings.reasoning_effort`` for why the default is 'minimal' — on the voice path this is a
    hard requirement rather than a tuning preference, since the provider's own default put a
    routine booking turn at 21s against a 20s delegation timeout.

    ``thinking`` is DeepSeek's own switch (``Settings.deepseek_thinking``), sent in the request
    body only when set — :func:`_deepseek_thinking` sets it for DeepSeek alone, because other
    providers reject a field they do not know. DeepSeek ignores ``reasoning_effort``.

    The httpx clients are passed in rather than left to the SDK, whose own client drops an idle
    connection after 5 s (brain-voice-warm-path FR-001). They keep the SDK client's redirect
    following, so nothing else about a request changes.
    """
    from langchain_openai import ChatOpenAI
    from pydantic import SecretStr

    extra: dict[str, Any] = {}
    if reasoning_effort:
        extra["reasoning_effort"] = reasoning_effort
    if thinking:
        extra["extra_body"] = {"thinking": {"type": thinking}}

    return ChatOpenAI(
        model=model_id,
        base_url=base_url,
        api_key=SecretStr(api_key),
        max_completion_tokens=max_tokens,
        max_retries=2,
        timeout=30,
        streaming=True,
        http_client=sync_client("model", keepalive_seconds, timeout=30, follow_redirects=True),
        http_async_client=async_client(
            "model", keepalive_seconds, timeout=30, follow_redirects=True
        ),
        http_socket_options=(),  # as in `_mantle_chat_model`
        **extra,
    )


@lru_cache(maxsize=8)
def _runtime_chat_model(model_id: str, region: str, max_tokens: int) -> Any:
    """One ``ChatBedrockConverse`` per model on the bedrock-runtime surface, built once per process.

    It was built on every agent pass, and each build makes fresh boto3 clients, so a new urllib3
    pool: on this surface no connection was ever reused (brain-voice-warm-path FR-006). urllib3
    keeps a pooled connection until the far end closes it and has no idle expiry to set (A2), so
    building the client once is what keeps its connections.
    """
    from langchain_aws import ChatBedrockConverse

    model = ChatBedrockConverse(model=model_id, region_name=region, max_tokens=max_tokens)
    record_runtime_connections(model.client)
    return model


@lru_cache(maxsize=8)
def _claude_cli_chat_model(
    model_id: str, cli: str, timeout_seconds: float, concurrency: int, debug_dir: str = ""
) -> Any:
    """One ``ChatClaudeCli`` per model: the 'claude_cli' provider, LOCAL EVAL/DEV ONLY
    (``brain/claude_cli_model.py``; ``Settings`` refuses it outside dev). Each call is a
    ``claude -p`` subprocess on the owner's subscription; there is no client or connection to
    keep, but one instance per model keeps ``build_model``'s per-tier binding stable."""
    from concierge.brain.claude_cli_model import ChatClaudeCli

    return ChatClaudeCli(
        model=model_id,
        cli=cli,
        timeout_seconds=timeout_seconds,
        max_concurrency=concurrency,
        debug_dir=debug_dir,
    )


def _claude_cli_for(settings: Settings, tier: ModelTier) -> Any:
    import shutil

    model_id = settings.claude_cli_model(tier)
    if not model_id:
        raise ModelConfigError(
            f"model provider 'claude_cli' is selected for the {tier} tier but "
            f"CONCIERGE_CLAUDE_CLI_MODEL_{tier.upper()} is empty"
        )
    cli = shutil.which(settings.claude_cli_path)
    if cli is None:
        raise ModelConfigError(
            f"CONCIERGE_CLAUDE_CLI_PATH={settings.claude_cli_path!r} is not an installed command"
        )
    return _claude_cli_chat_model(
        model_id,
        cli,
        settings.claude_cli_timeout_seconds,
        settings.claude_cli_concurrency,
        settings.claude_cli_debug_dir,
    )


def _deepseek_thinking(settings: Settings, provider: str) -> str:
    """The ``thinking`` mode to send for ``provider``, or "" to send none.

    Keyed on the provider: the named 'deepseek' provider always gets it. The generic
    ``bedrock_endpoint='openai'`` surface has no provider name, only a base URL (local dev points
    it at DeepSeek), so it gets the field only when that URL is DeepSeek's own configured host
    (``deepseek_base_url``) — a configured value compared with a configured value, not a
    hard-coded host. Any other provider would reject the field.
    """
    if provider == "deepseek":
        return settings.deepseek_thinking
    if (
        provider == "default"
        and settings.bedrock_endpoint == "openai"
        and settings.openai_base_url
        and urlsplit(settings.openai_base_url).hostname
        == urlsplit(settings.deepseek_base_url).hostname
    ):
        return settings.deepseek_thinking
    return ""


def model_id_for(tier: ModelTier) -> str:
    """The model id :func:`build_model` asks for on ``tier``, by the same choice it makes.

    A keyed provider's own model id when one serves the tier, else the endpoint's
    (``Settings.model_id``). Reading only the latter, every usage line in dev named no model at
    all: dev's tier runs on DeepSeek, with no Bedrock id configured (audit 2026-10-14). "" for a
    provider that is not fully configured, which :func:`build_model` refuses to build.
    """
    settings = get_settings()
    provider = settings.provider_for(tier)
    if provider == "default":
        return settings.model_id(tier)
    if provider == "claude_cli":
        return settings.claude_cli_model(tier)
    try:
        model_id, _, _ = settings.provider_credentials(provider, tier)
    except ValueError:
        return ""
    return model_id


def chat_model_for(tier: ModelTier) -> Any:
    """``tier``'s chat model with no tools bound: the one client, and its connections, the tier's
    every turn goes through. Raises :class:`ModelConfigError` for a tier with no usable model.

    The client itself is built once per process per model (``_mantle_chat_model``,
    ``_openai_chat_model``, ``_runtime_chat_model``), on every surface (brain-voice-warm-path
    FR-006). Startup warm-up reaches the client through here (``api/warm_up.py``).
    """
    with _BUILD_LOCK:
        return _chat_model(get_settings(), tier)


def _chat_model(settings: Settings, tier: ModelTier) -> Any:
    # A named provider routes this tier away from `bedrock_endpoint` entirely. Additive by
    # construction: with no override configured this is 'default' and the endpoint logic below
    # runs exactly as it always has, so Bedrock keeps working while other providers exist
    # alongside it. Each keyed provider is a plain OpenAI-compatible client, same as mantle.
    provider = settings.provider_for(tier)
    keepalive = settings.outbound_keepalive_seconds
    if provider == "claude_cli":
        # Local eval/dev only: Claude through the Claude Code CLI, no network client here.
        return _claude_cli_for(settings, tier)
    if provider != "default":
        try:
            provider_model_id, base_url, api_key = settings.provider_credentials(provider, tier)
        except ValueError as exc:
            raise ModelConfigError(str(exc)) from exc
        return _openai_chat_model(
            provider_model_id,
            base_url,
            api_key,
            settings.bedrock_max_tokens,
            settings.reasoning_effort,
            _deepseek_thinking(settings, provider),
            keepalive_seconds=keepalive,
        )

    model_id = settings.model_id(tier)

    if settings.bedrock_endpoint == "openai":
        if not model_id:
            raise ModelConfigError(
                f"no model configured for the {tier} tier — set CONCIERGE_BEDROCK_MODEL_"
                f"{tier.upper()} to a bare provider model ID (e.g. deepseek-chat)"
            )
        if not settings.openai_base_url:
            raise ModelConfigError(
                "bedrock_endpoint='openai' needs CONCIERGE_OPENAI_BASE_URL "
                "(e.g. https://api.deepseek.com)"
            )
        if not settings.openai_api_key:
            raise ModelConfigError("bedrock_endpoint='openai' needs CONCIERGE_OPENAI_API_KEY")
        return _openai_chat_model(
            model_id,
            settings.openai_base_url.rstrip("/"),
            settings.openai_api_key,
            settings.bedrock_max_tokens,
            settings.reasoning_effort,
            _deepseek_thinking(settings, provider),
            keepalive_seconds=keepalive,
        )
    if settings.bedrock_endpoint == "mantle":
        verify_mantle_model_id(model_id, tier)
        return _mantle_chat_model(
            model_id,
            settings.mantle_base_url(),
            settings.aws_region,
            settings.bedrock_max_tokens,
            keepalive,
        )
    verify_profile_id(model_id, tier)
    return _runtime_chat_model(model_id, settings.aws_region, settings.bedrock_max_tokens)


# Each tier's tool-bound model, kept with the settings it was built from (brain-voice-warm-path
# FR-005). Keyed on the tier and the catalog's names and descriptions: binding turns the tools into
# their schemas, so two catalogs that agree on those bind to the same model whatever backend their
# tools close over. A settings reload (`get_settings.cache_clear()`) yields a new Settings, and an
# entry built from another one is never served (EC-017).
_BOUND: dict[tuple[ModelTier, tuple[tuple[str, str], ...]], tuple[Settings, Any]] = {}
# Held around every build. Warm-up builds both tiers at once, off the event loop
# (`api/warm_up.py`), and two tiers on one model must end up on one client: `lru_cache` alone would
# let two threads each build it, and keep only the second.
_BUILD_LOCK = threading.Lock()


def _catalog_key(tools: list[Any]) -> tuple[tuple[str, str], ...] | None:
    """The catalog as the model sees it, or ``None`` for one with an unnamed entry (not cached)."""
    key: list[tuple[str, str]] = []
    for item in tools:
        name = getattr(item, "name", None)
        if not isinstance(name, str):
            return None
        key.append((name, str(getattr(item, "description", ""))))
    return tuple(key)


def build_model(
    tier: ModelTier = ModelTier.FAST, tools: list[Any] | None = None
) -> Runnable[Any, Any]:
    """The (optionally tool-bound) chat model for the given tier on the configured endpoint.

    Imports are local so config/tests don't require AWS creds just to import the package. Returns a
    ``Runnable`` because ``bind_tools`` yields a bound runnable, not a bare chat model.

    Called on every agent pass and every side reply (``brain/graph.py::_model_for``), and builds
    on the first call only (brain-voice-warm-path FR-005): the tool-bound model is kept per tier and
    catalog and handed back from then on, and the client under it is built once per model. What a
    pass sends is unchanged by that (FR-007): the system prompt is passed with each call, never
    bound, and the tools bound are the catalog the pass asked for.
    """
    settings = get_settings()
    catalog = _catalog_key(tools) if tools else None
    # Every pass after the first: a plain read, no lock, so a pass never waits on a build.
    cached = _BOUND.get((tier, catalog)) if catalog is not None else None
    if cached is not None and cached[0] is settings:
        return cast("Runnable[Any, Any]", cached[1])
    with _BUILD_LOCK:
        if not tools:
            return cast("Runnable[Any, Any]", _chat_model(settings, tier))
        if catalog is None:
            return cast("Runnable[Any, Any]", _chat_model(settings, tier).bind_tools(tools))
        # Read again: warm-up may have built it while this call waited for the lock.
        cached = _BOUND.get((tier, catalog))
        if cached is not None and cached[0] is settings:
            return cast("Runnable[Any, Any]", cached[1])
        bound = _chat_model(settings, tier).bind_tools(tools)
        _BOUND[(tier, catalog)] = (settings, bound)
    return cast("Runnable[Any, Any]", bound)
