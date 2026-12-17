"""The brain's model factory on its two Bedrock surfaces (ADR-0010; dev 2026-08-20).

Why two: the dev account's bedrock-runtime on-demand quotas are 0 for every model (non-adjustable,
"Too many tokens per day" on the first token), while the bedrock-mantle endpoint — a separate quota
pool — serves the same models and answered live. The factory must pick the right client, the right
model-ID shape, and the right auth for each, and the rest of the brain must not leak a Converse-only
construct (the prompt cache point) onto the OpenAI-compatible surface.
"""

from __future__ import annotations

import pytest

from concierge.api import turn_error_message
from concierge.brain import model as model_module
from concierge.brain.model import (
    ModelConfigError,
    _BedrockBearerAuth,
    build_model,
    verify_mantle_model_id,
    verify_profile_id,
)
from concierge.config import ModelTier, Settings, get_settings


@pytest.fixture(autouse=True)
def _fresh_settings(monkeypatch):
    get_settings.cache_clear()
    model_module._mantle_chat_model.cache_clear()
    model_module._openai_chat_model.cache_clear()
    monkeypatch.delenv("CONCIERGE_BEDROCK_ENDPOINT", raising=False)
    monkeypatch.delenv("CONCIERGE_BEDROCK_MANTLE_BASE_URL", raising=False)
    yield
    get_settings.cache_clear()
    model_module._mantle_chat_model.cache_clear()
    model_module._openai_chat_model.cache_clear()


# --- Settings ------------------------------------------------------------------------------------


def test_runtime_is_the_default_endpoint_and_mantle_url_derives_from_region(monkeypatch) -> None:
    assert Settings().bedrock_endpoint == "runtime"
    assert Settings().mantle_base_url() == "https://bedrock-mantle.us-east-1.api.aws/v1"

    monkeypatch.setenv("CONCIERGE_AWS_REGION", "eu-west-2")
    assert Settings().mantle_base_url() == "https://bedrock-mantle.eu-west-2.api.aws/v1"

    monkeypatch.setenv("CONCIERGE_BEDROCK_MANTLE_BASE_URL", "https://example.test/v1/")
    assert Settings().mantle_base_url() == "https://example.test/v1", "explicit wins, no slash"


def test_an_unknown_endpoint_is_rejected_at_startup(monkeypatch) -> None:
    monkeypatch.setenv("CONCIERGE_BEDROCK_ENDPOINT", "bedrock-classic")
    with pytest.raises(ValueError):
        Settings()


# --- Model-ID shape per endpoint -----------------------------------------------------------------


def test_runtime_rejects_a_bare_claude_id_and_mantle_rejects_a_profile() -> None:
    # Runtime: a bare anthropic.* ID is a base model, not invokable on demand (ADR-0010).
    with pytest.raises(ModelConfigError):
        verify_profile_id("anthropic.claude-haiku-4-5", ModelTier.FAST)
    verify_profile_id("us.anthropic.claude-haiku-4-5", ModelTier.FAST)

    # Mantle: the opposite — no inference profiles exist there, bare IDs only.
    with pytest.raises(ModelConfigError, match="bare model ID"):
        verify_mantle_model_id("us.qwen.qwen3-next-80b-a3b-instruct", ModelTier.FAST)
    with pytest.raises(ModelConfigError):
        verify_mantle_model_id("", ModelTier.DEEP)
    verify_mantle_model_id("qwen.qwen3-next-80b-a3b-instruct", ModelTier.FAST)


# --- Factory picks the client for the endpoint ---------------------------------------------------


def test_mantle_builds_a_chat_completions_client_against_the_mantle_url(monkeypatch) -> None:
    """The whole point: on mantle the brain speaks OpenAI Chat Completions to
    bedrock-mantle.<region>.api.aws with the bare model ID — never ChatBedrockConverse, never a
    profile ID — and every call is capped by bedrock_max_tokens."""
    from langchain_openai import ChatOpenAI

    monkeypatch.setenv("CONCIERGE_BEDROCK_ENDPOINT", "mantle")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "qwen.qwen3-next-80b-a3b-instruct")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MAX_TOKENS", "321")

    model = build_model(ModelTier.FAST)

    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "qwen.qwen3-next-80b-a3b-instruct"
    assert model.openai_api_base == "https://bedrock-mantle.us-east-1.api.aws/v1"
    assert model.max_tokens == 321
    assert model.streaming is True
    # Bound tools still come back as a runnable over the same client.
    assert build_model(ModelTier.FAST, tools=[_noop_tool()]) is not model


def test_mantle_rejects_a_profile_id_before_any_network_call(monkeypatch) -> None:
    monkeypatch.setenv("CONCIERGE_BEDROCK_ENDPOINT", "mantle")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "us.anthropic.claude-haiku-4-5")
    with pytest.raises(ModelConfigError):
        build_model(ModelTier.FAST)


def test_runtime_still_builds_converse_with_the_token_cap(monkeypatch) -> None:
    from langchain_aws import ChatBedrockConverse

    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "us.anthropic.claude-haiku-4-5")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MAX_TOKENS", "256")

    model = build_model(ModelTier.FAST)

    assert isinstance(model, ChatBedrockConverse)
    assert model.model_id == "us.anthropic.claude-haiku-4-5"
    assert model.max_tokens == 256


def test_the_mantle_client_is_built_once_per_model_not_per_turn(monkeypatch) -> None:
    """`build_model` runs inside the agent node on every turn; the httpx pools and the bearer
    refresh must not be recreated each time."""
    monkeypatch.setenv("CONCIERGE_BEDROCK_ENDPOINT", "mantle")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "qwen.qwen3-next-80b-a3b-instruct")

    assert build_model(ModelTier.FAST) is build_model(ModelTier.FAST)


# --- Auth: a short-lived Bedrock API key, refreshed inside its lifetime -------------------------


def test_bearer_is_minted_lazily_cached_and_refreshed_before_expiry(monkeypatch) -> None:
    now = {"t": 1_000.0}
    minted: list[int] = []

    auth = _BedrockBearerAuth("us-east-1", clock=lambda: now["t"])
    monkeypatch.setattr(auth, "_mint", lambda: (minted.append(1), f"tok-{len(minted)}")[1])

    assert auth.token() == "tok-1"
    assert auth.token() == "tok-1", "cached within the refresh window"
    now["t"] += model_module._BEARER_REFRESH_AFTER_SECONDS - 1
    assert auth.token() == "tok-1"
    now["t"] += 2
    assert auth.token() == "tok-2", "re-minted once the refresh window has elapsed"
    assert model_module._BEARER_REFRESH_AFTER_SECONDS < model_module._BEARER_TTL_SECONDS


def test_bearer_overrides_the_sdk_authorization_header_on_every_request(monkeypatch) -> None:
    import httpx

    auth = _BedrockBearerAuth("us-east-1")
    monkeypatch.setattr(auth, "_mint", lambda: "bedrock-api-key-xyz")
    request = httpx.Request(
        "POST",
        "https://bedrock-mantle.us-east-1.api.aws/v1/chat/completions",
        headers={"Authorization": "Bearer placeholder-from-the-sdk"},
    )

    flow = auth.sync_auth_flow(request)
    sent = next(flow)

    assert sent.headers["Authorization"] == "Bearer bedrock-api-key-xyz"


# --- Nothing Converse-only leaks onto mantle -----------------------------------------------------


def test_the_prompt_cache_point_is_never_sent_on_mantle(monkeypatch) -> None:
    from concierge.brain.prompts import system_message

    monkeypatch.setenv("CONCIERGE_BEDROCK_PROMPT_CACHING", "true")
    monkeypatch.setenv("CONCIERGE_BEDROCK_ENDPOINT", "runtime")
    get_settings.cache_clear()
    assert isinstance(system_message().content, list), "runtime + caching on → cachePoint block"

    monkeypatch.setenv("CONCIERGE_BEDROCK_ENDPOINT", "mantle")
    get_settings.cache_clear()
    assert isinstance(system_message().content, str), "mantle → plain text, no cachePoint"


# --- A throttle is named to the caller; everything else stays generic --------------------------


class ThrottlingException(Exception):  # noqa: N818 - mirrors botocore's class name on purpose
    pass


class RateLimitError(Exception):  # noqa: N818 - mirrors the OpenAI SDK's class name on purpose
    pass


@pytest.mark.parametrize(
    "exc",
    [
        ThrottlingException("reached max retries: 4: Too many tokens per day"),
        RateLimitError("Error code: 429"),
        RuntimeError("ThrottlingException wrapped by a retry helper"),
    ],
)
def test_a_model_throttle_is_reported_as_a_usage_limit(exc: BaseException) -> None:
    assert "usage limit" in turn_error_message(exc)


def test_other_failures_stay_generic() -> None:
    assert turn_error_message(RuntimeError("boom")) == "the concierge hit an error on this turn"
    assert turn_error_message(ValueError("bad json")) == "the concierge hit an error on this turn"


def _noop_tool():
    from langchain_core.tools import tool

    @tool
    def noop(x: str) -> str:
        """No-op."""
        return x

    return noop


# --- Named providers, alongside the endpoint above -------------------------------------------
# `bedrock_endpoint` keeps selecting the DEFAULT provider; these add further providers that are
# configured at the SAME time. The property under test throughout is that adding one takes
# nothing away: Bedrock must keep working exactly as before.


def _deepseek_env(monkeypatch, **extra: str) -> None:
    monkeypatch.setenv("CONCIERGE_DEEPSEEK_API_KEY", "sk-test-key")
    for name, value in extra.items():
        monkeypatch.setenv(name, value)


def test_no_override_leaves_the_endpoint_path_untouched(monkeypatch) -> None:
    """The additive guarantee. A configured provider that no tier selects changes nothing."""
    _deepseek_env(monkeypatch)
    settings = Settings()
    assert settings.bedrock_endpoint == "runtime"
    assert settings.provider_for(ModelTier.FAST) == "default"
    assert settings.provider_for(ModelTier.DEEP) == "default"


def test_a_provider_routes_one_tier_while_the_other_stays_on_the_default(monkeypatch) -> None:
    """Per-tier routing: DeepSeek serves fast, Bedrock still serves deep, in one process."""
    _deepseek_env(monkeypatch, CONCIERGE_MODEL_PROVIDER_FAST="deepseek")
    settings = Settings()
    assert settings.provider_for(ModelTier.FAST) == "deepseek"
    assert settings.provider_for(ModelTier.DEEP) == "default"
    # The Bedrock surface is untouched by the presence of a keyed provider.
    assert settings.bedrock_endpoint == "runtime"


def test_configured_providers_lists_default_plus_complete_ones(monkeypatch) -> None:
    _deepseek_env(monkeypatch)
    assert Settings().configured_providers == ("default", "deepseek")


def test_a_provider_missing_its_base_url_is_not_reported_as_configured(monkeypatch) -> None:
    """Half-configured must read as absent, not as present-and-broken."""
    _deepseek_env(monkeypatch, CONCIERGE_DEEPSEEK_BASE_URL="")
    assert Settings().configured_providers == ("default",)


def test_selecting_an_incomplete_provider_names_the_missing_variable(monkeypatch) -> None:
    """Fails where it is selected, naming the fix — not at the first model call."""
    monkeypatch.setenv("CONCIERGE_MODEL_PROVIDER_FAST", "deepseek")
    monkeypatch.setenv("CONCIERGE_DEEPSEEK_API_KEY", "")
    with pytest.raises(ValueError, match="CONCIERGE_DEEPSEEK_API_KEY"):
        Settings().provider_credentials("deepseek", ModelTier.FAST)


def test_an_unknown_provider_name_is_rejected(monkeypatch) -> None:
    with pytest.raises(ValueError, match="unknown model provider"):
        Settings().provider_credentials("gemini", ModelTier.FAST)


def test_provider_credentials_resolve_as_a_matching_set(monkeypatch) -> None:
    _deepseek_env(monkeypatch)
    model_id, base_url, api_key = Settings().provider_credentials("deepseek", ModelTier.FAST)
    assert (model_id, base_url, api_key) == (
        "deepseek-v4-flash",
        "https://api.deepseek.com",
        "sk-test-key",
    )


def test_build_model_uses_the_named_provider_not_the_endpoint(monkeypatch) -> None:
    """The end-to-end wiring: a routed tier must build the provider's client, not Bedrock's."""
    _deepseek_env(monkeypatch, CONCIERGE_MODEL_PROVIDER_FAST="deepseek")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "qwen.qwen3-next-80b-a3b")
    built = build_model(ModelTier.FAST)
    assert built.model_name == "deepseek-v4-flash"
    assert str(built.openai_api_base).rstrip("/") == "https://api.deepseek.com"


# --- DeepSeek's thinking switch (2026-10-08) ----------------------------------------------------
# DeepSeek ignores `reasoning_effort`; its own `thinking` field is what turns the hidden reasoning
# off. Asserted on the request that actually leaves the process, not on the client's attributes:
# the field must reach DeepSeek, and must never reach a provider that rejects unknown fields.


def _sent_body(monkeypatch, tier: ModelTier = ModelTier.FAST) -> dict:
    """The JSON body the built model sends on one call, captured at httpx and answered with a 400
    (which the SDK does not retry) so nothing leaves the process."""
    import json

    import httpx

    sent: list[dict] = []

    def send(self, request, **_kwargs):
        sent.append(json.loads(request.content))
        return httpx.Response(400, json={"error": {"message": "captured"}}, request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    with pytest.raises(Exception, match="captured"):
        build_model(tier).invoke("hi")
    assert len(sent) == 1
    return sent[0]


def test_the_deepseek_provider_sends_thinking_disabled_by_default(monkeypatch) -> None:
    _deepseek_env(monkeypatch, CONCIERGE_MODEL_PROVIDER_FAST="deepseek")
    assert _sent_body(monkeypatch)["thinking"] == {"type": "disabled"}


def test_deepseek_thinking_can_be_turned_back_on_without_code(monkeypatch) -> None:
    _deepseek_env(
        monkeypatch, CONCIERGE_MODEL_PROVIDER_DEEP="deepseek", CONCIERGE_DEEPSEEK_THINKING="enabled"
    )
    assert _sent_body(monkeypatch, ModelTier.DEEP)["thinking"] == {"type": "enabled"}


def test_an_unknown_thinking_value_fails_at_startup(monkeypatch) -> None:
    monkeypatch.setenv("CONCIERGE_DEEPSEEK_THINKING", "off")
    with pytest.raises(ValueError):
        Settings()


def test_no_other_provider_is_sent_the_thinking_field(monkeypatch) -> None:
    """OpenAI rejects a field it does not know; the switch is DeepSeek's alone."""
    monkeypatch.setenv("CONCIERGE_OPENAI_DIRECT_API_KEY", "sk-test-key")
    monkeypatch.setenv("CONCIERGE_OPENAI_DIRECT_MODEL_FAST", "gpt-5-mini")
    monkeypatch.setenv("CONCIERGE_MODEL_PROVIDER_FAST", "openai_direct")
    body = _sent_body(monkeypatch)
    assert "thinking" not in body
    assert body["reasoning_effort"] == "minimal", "the provider's own control still goes"


def test_the_openai_endpoint_pointed_at_deepseek_sends_thinking(monkeypatch) -> None:
    """Local dev points the generic surface at DeepSeek; its host is the only provider signal."""
    monkeypatch.setenv("CONCIERGE_BEDROCK_ENDPOINT", "openai")
    monkeypatch.setenv("CONCIERGE_OPENAI_BASE_URL", "https://api.deepseek.com/")
    monkeypatch.setenv("CONCIERGE_OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "deepseek-v4-flash")
    assert _sent_body(monkeypatch)["thinking"] == {"type": "disabled"}


def test_the_openai_endpoint_pointed_elsewhere_sends_no_thinking(monkeypatch) -> None:
    monkeypatch.setenv("CONCIERGE_BEDROCK_ENDPOINT", "openai")
    monkeypatch.setenv("CONCIERGE_OPENAI_BASE_URL", "https://api.example-llm.test/v1")
    monkeypatch.setenv("CONCIERGE_OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "some-model")
    assert "thinking" not in _sent_body(monkeypatch)
