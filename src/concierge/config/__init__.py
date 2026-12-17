"""Environment configuration (fail-fast on required values).

Mirrors the platform convention in ``squoot_be/internal/platform/config`` — required values are
validated at load and the process refuses to start without them.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from enum import StrEnum
from functools import lru_cache
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlsplit

from pydantic import BeforeValidator, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Bounded default for conversation-state TTL (FR-009, A4): long enough to outlive a live
# conversation and any pending confirmation hold (FR-011), short enough to bound the retained
# transcript footprint to roughly a day.
DEFAULT_CONVERSATION_TTL_MINUTES = 1440

# The only strings that count as a deliberate, explicit opt-out of trace masking (FR-005). Anything
# else — absent, empty, or malformed — resolves to masked (INV-003).
_MASKING_DISABLE_VALUES = frozenset({"false", "0", "no", "off"})


def _hostname_of(url: str) -> str:
    """Extract just the hostname from a URL/host/host:port string, empty if not derivable.

    FR-024/INV-005's allowlist is checked by hostname, not full URL, so a scheme, port, path or
    trailing slash never causes a false negative. ``urlsplit`` needs a scheme to find the netloc,
    so a bare ``host:port`` (as e.g. a raw Redis or Postgres URL's netloc always is) is retried with
    one prepended.
    """
    candidate = url.strip()
    if not candidate:
        return ""
    parsed = urlsplit(candidate)
    if not parsed.hostname:
        parsed = urlsplit(f"//{candidate}")
    return parsed.hostname or ""


def _coerce_trace_masking_enabled(value: Any) -> bool:
    """FR-004/FR-005/INV-003: masking is the default; only one exact value turns it off.

    Pydantic's normal ``bool`` coercion *raises* on a value it doesn't recognize, which would
    crash startup rather than protect it — the opposite of INV-003 ("the safe posture is the
    default posture"). This validator never raises: anything that isn't a recognized, explicit
    opt-out string collapses to ``True`` (masked), including empty strings and garbage input.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return True
    text = str(value).strip().lower()
    if not text:
        return True
    return text not in _MASKING_DISABLE_VALUES


def _coerce_conversation_ttl_minutes(value: Any) -> int:
    """FR-009/INV-003: absent, empty, or malformed input all fall back to the bounded default.

    Never resolves to 0/negative (unlimited retention) and never raises — an invalid value must
    degrade to the protective bounded default, not crash startup or silently disable expiry.
    """
    if value is None:
        return DEFAULT_CONVERSATION_TTL_MINUTES
    if isinstance(value, bool):
        return DEFAULT_CONVERSATION_TTL_MINUTES
    if isinstance(value, int):
        parsed = value
    else:
        text = str(value).strip()
        if not text:
            return DEFAULT_CONVERSATION_TTL_MINUTES
        try:
            parsed = int(text)
        except ValueError:
            return DEFAULT_CONVERSATION_TTL_MINUTES
    return parsed if parsed > 0 else DEFAULT_CONVERSATION_TTL_MINUTES


# CloudWatch Logs' own rule for a log group name: 1-512 of these characters.
_LOG_GROUP_NAME = re.compile(r"[.\-_/#A-Za-z0-9]{1,512}")


def _coerce_conversation_log_group(value: Any) -> str | None:
    """FR-016/INV-003: the conversation log is OFF unless one well-formed group is named.

    Absent, empty, whitespace-only or malformed input all resolve to ``None`` (off), never to a
    startup crash: off is the protective posture for a sink that holds the caller's own words, so a
    typo in a deployment's variable disables the log rather than taking the service down.
    """
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    if not _LOG_GROUP_NAME.fullmatch(text):
        return None
    return text


def _blank_as_none(value: Any) -> Any:
    """An empty env value reads as unset (``None``) rather than failing ``int`` parsing — so an
    optional setting can be switched back off by blanking it, not only by deleting it."""
    if isinstance(value, str) and not value.strip():
        return None
    return value


# How far a search around the CALLER'S OWN POSITION reaches when they have not said. A booking is
# somewhere the caller travels to, so this is a "near me" radius, not a regional one: wide enough to
# cross a few suburbs, narrow enough that the shortlist read aloud is somewhere they would go. A
# category search ("a barber") is narrower still than a name search, so 5 km already yields a full
# shortlist in a city; the search widens it only for a poor location fix (see
# ``tools/backend_http.py::HttpBackend.search_providers``).
DEFAULT_SEARCH_RADIUS_KM = 5.0

# The widest radius squoot_be's search route accepts (its SEARCH_MAX_RADIUS_KM; a larger value is a
# 422). Also the ceiling a configured default is held to, so a typo cannot configure a search the
# backend refuses on every call.
MAX_SEARCH_RADIUS_KM = 100.0


def _coerce_search_default_radius_km(value: Any) -> float:
    """Absent, empty, malformed or out-of-range input all fall back to the default radius.

    Never raises. A bad value here must not stop the service from starting, and it must not reach
    the backend either: a non-positive or over-maximum radius is a 422 on every search, which a
    caller hears as the booking system being broken. ``(0, MAX_SEARCH_RADIUS_KM]`` is the only
    range the backend accepts, so it is the only range honoured.
    """
    if value is None or isinstance(value, bool):
        return DEFAULT_SEARCH_RADIUS_KM
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return DEFAULT_SEARCH_RADIUS_KM
    # NaN fails both comparisons (and infinity the upper one), so both land on the default too.
    if not 0 < parsed <= MAX_SEARCH_RADIUS_KM:
        return DEFAULT_SEARCH_RADIUS_KM
    return parsed


# Phase 2 routine defaults (concierge-agent-parity A2): at most 1 suggestion a day and 3 a week per
# user, none between 21:00 and 09:00 in the user's own time zone.
DEFAULT_ROUTINE_DAILY_CAP = 1
DEFAULT_ROUTINE_WEEKLY_CAP = 3
DEFAULT_ROUTINE_QUIET_START = "21:00"
DEFAULT_ROUTINE_QUIET_END = "09:00"
# The Lambda worker's bounds (references.md "Lambda configuration"): function timeout 60 s, SQS
# visibility timeout 360 s. A running job's claim must outlive the run (no concurrent duplicate)
# and lapse before SQS redelivers a run that died holding it: the claim is taken up to one function
# timeout after the message is received, so its TTL must stay under visibility - function = 300 s.
ROUTINE_FUNCTION_TIMEOUT_SECONDS = 60
ROUTINE_VISIBILITY_TIMEOUT_SECONDS = 360
DEFAULT_ROUTINE_CLAIM_TTL_SECONDS = 240
MIN_ROUTINE_CLAIM_TTL_SECONDS = ROUTINE_FUNCTION_TIMEOUT_SECONDS + 1
MAX_ROUTINE_CLAIM_TTL_SECONDS = (
    ROUTINE_VISIBILITY_TIMEOUT_SECONDS - ROUTINE_FUNCTION_TIMEOUT_SECONDS - 1
)
# One routine run's model bound, well under the function timeout: reads, the push and a cold start
# share the rest. A slow model is cut off and the job retried, never hard-killed holding its claim.
DEFAULT_ROUTINE_BRAIN_TIMEOUT_SECONDS = 40.0
MAX_ROUTINE_BRAIN_TIMEOUT_SECONDS = 50.0

_WORKER_ENABLE_VALUES = frozenset({"true", "1", "yes", "on"})
_CLOCK = re.compile(r"([01]\d|2[0-3]):([0-5]\d)")


def _coerce_worker_enabled(value: Any) -> bool:
    """The worker kill switch: on only for an explicit true. Never raises.

    Off is the protective posture for a background sender, so empty or malformed input stops
    every job rather than crashing startup or, worse, reading as on.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in _WORKER_ENABLE_VALUES


def _cap_coercer(
    default: int, minimum: int = 0, maximum: int | None = None
) -> Callable[[Any], int]:
    """A whole number from ``minimum`` to ``maximum`` (when given), else ``default``. Never
    raises."""

    def coerce(value: Any) -> int:
        if value is None or isinstance(value, bool):
            return default
        if isinstance(value, int):
            parsed = value
        else:
            try:
                parsed = int(str(value).strip())
            except ValueError:
                return default
        if maximum is not None and parsed > maximum:
            return default
        return parsed if parsed >= minimum else default

    return coerce


def _brain_timeout(value: Any) -> float:
    """Seconds in (0, ``MAX_ROUTINE_BRAIN_TIMEOUT_SECONDS``], else the default. Never raises: a
    bound at or past the function timeout would let Lambda kill a run holding its claim."""
    if value is None or isinstance(value, bool):
        return DEFAULT_ROUTINE_BRAIN_TIMEOUT_SECONDS
    try:
        parsed = float(str(value).strip())
    except ValueError:
        return DEFAULT_ROUTINE_BRAIN_TIMEOUT_SECONDS
    # NaN fails the comparison too.
    if not 0 < parsed <= MAX_ROUTINE_BRAIN_TIMEOUT_SECONDS:
        return DEFAULT_ROUTINE_BRAIN_TIMEOUT_SECONDS
    return parsed


def _clock_coercer(default: str) -> Callable[[Any], str]:
    """A wall-clock ``HH:MM`` (24-hour), else ``default``. Never raises."""

    def coerce(value: Any) -> str:
        if value is None or isinstance(value, bool):
            return default
        text = str(value).strip()
        return text if _CLOCK.fullmatch(text) else default

    return coerce


# Key under which the caller's modality (text|voice) travels in the LangGraph RunnableConfig's
# ``configurable`` map — out-of-band, like the principal, so it never enters the message history.
# Lives here because the API layer and the brain both need it and neither should import the other.
MODALITY_CONFIG_KEY = "modality"

# Key under which the caller's approximate location travels in that same ``configurable`` map.
#
# A SEARCH HINT, never an authorization input. The value is asserted by the client and carries no
# signature, so it may bias or describe a search and nothing else: it must never decide what a
# caller is allowed to see, or the whole tenancy model would rest on a header anyone can forge.
# That is why it lives beside the modality rather than on ``Principal``, whose contract is that it
# holds only *verified* claims. If location ever needs to gate access, it has to be signed into the
# permission artifact first — a different mechanism, not a wider use of this one.
LOCATION_CONFIG_KEY = "user_location"

# Key under which the caller's own IANA timezone travels in that same ``configurable`` map.
#
# Same posture as the location above: client-asserted where it comes from the device, verified
# only when it comes from ``users.timezone``, and in NEITHER case an authorization input. It says
# which clock to state a date in, nothing more.
#
# It exists because a date is otherwise unresolvable on this side. ``current_date`` can resolve a
# business location's zone, and squoot_be has no geocoding route to resolve a prose AREA, so with
# no business chosen the only remaining answer was UTC — and a caller told "today is Tuesday" by a
# UTC clock at 23:30 their time is told the wrong day. The voice preload already resolves this zone
# for the realtime agent; this key carries the same answer to the brain, which is a DIFFERENT model
# with its own context and cannot see that preload.
TIMEZONE_CONFIG_KEY = "caller_timezone"

# Key under which the accuracy of the caller's device location fix travels, in METRES — the radius
# of the circle the device says the position lies within.
#
# Same posture as ``LOCATION_CONFIG_KEY`` (client-asserted, a search hint only). It exists because a
# coarse fix ("somewhere within 3 km", the iOS approximate-location setting) searched with a 1 km
# radius silently excludes the caller's own street: the search radius must not be tighter than the
# fix is. Absent whenever the client sent no accuracy, or one that failed validation.
LOCATION_ACCURACY_CONFIG_KEY = "user_location_accuracy_m"

# Key under which WHY the caller's device sent no precise position travels: ``off`` (permission
# denied or restricted, or location services disabled), ``approximate`` (reduced accuracy, beside
# an approximate position) or ``unavailable`` (permission on, no fix in time). Absent with a precise
# fix, and whenever the client sent none or an unknown value. Same posture as the position: a hint
# the concierge uses to word one Settings tip, never an authorization input.
LOCATION_STATUS_CONFIG_KEY = "user_location_status"

# Key under which a tapped concierge suggestion's context travels (concierge-agent-parity FR-030,
# FR-031): the short block the agent node appends after the cache point, written by the API only
# once the suggestion's owner is the verified caller and its slot was re-checked. Out-of-band like
# the keys above, so it never enters the message history; one turn only, never checkpointed state.
SUGGESTION_CONFIG_KEY = "suggestion_tap"
# Beside it, on a live tap only: the suggestion's re-checked time and price as trusted evidence for
# the reply verifier (T2.15, ``brain/grounding.py``), so a correct restatement is not re-drafted.
SUGGESTION_EVIDENCE_CONFIG_KEY = "suggestion_tap_evidence"


class Initiator(StrEnum):
    """Who started a run of the brain (concierge-agent-parity FR-024, INV-001).

    ``CALLER``: a person in a live conversation, with the full catalog behind hold → yes → confirm.
    ``ROUTINE``: a background job with no person present. Its catalog is read tools only, so it can
    never propose a hold, commit one or write a calendar item.
    """

    CALLER = "caller"
    ROUTINE = "routine"


# Key under which a run's ``Initiator`` travels in the ``configurable`` map. Absent means a caller.
# Any value other than ``"caller"`` reads as a routine: the protective side, since a routine run
# loses every write. The graph is also built per initiator (``build_graph(initiator=...)``), so a
# routine graph never even shows the model a write tool; this key is the run-time second layer.
INITIATOR_CONFIG_KEY = "initiator"


class ModelTier(StrEnum):
    """Bedrock model tiers (D1.3 — fast default, escalate on complex turns).

    Concrete Bedrock model IDs are injected via env so we can validate/swap them at build time in
    ``us-east-1`` without a code change (DECISIONS D1.5).
    """

    FAST = "fast"
    DEEP = "deep"


# Key under which an agent pass's reply carries, in its ``response_metadata``, the tier that served
# it (fast-deep-lane-routing FR-013). Lives here because the brain writes it and the eval harness
# reads it, and the harness must not reach into the brain. No provider sends a message's response
# metadata to its model, so the stamp is never model-visible.
MODEL_TIER_METADATA_KEY = "model_tier"


class Settings(BaseSettings):
    """Concierge service settings, loaded from the environment / ``.env``."""

    model_config = SettingsConfigDict(
        env_prefix="CONCIERGE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # Aliased fields (the Langfuse keys) must stay constructible by their Python field
        # names too — tests and ``Settings(...)`` callers use those, not the env aliases.
        populate_by_name=True,
    )

    # --- Runtime -----------------------------------------------------------------
    env: str = Field(default="dev", description="dev | staging | production")
    log_level: str = "INFO"
    # --- Bedrock (brain) ---------------------------------------------------------
    aws_region: str = "us-east-1"
    bedrock_model_fast: str = Field(
        default="",
        description=(
            "Cross-region inference profile ID for the fast/default tier (e.g. us.anthropic.claude-*)."
            " ADR-0010: current Claude models are not invokable by base model ID. Required in non-dev."
        ),
    )
    bedrock_model_deep: str = Field(
        default="",
        description="Inference profile ID for the escalation tier. Required in non-dev.",
    )
    bedrock_endpoint: Literal["runtime", "mantle", "openai"] = Field(
        default="runtime",
        description=(
            "Which surface the brain calls. 'openai' = any OpenAI-compatible Chat Completions "
            "provider (DeepSeek, etc.) via ChatOpenAI with a real stored API key — LOCAL DEV "
            "ONLY, and the only option that needs no AWS credentials at all. It exists because "
            "the dev account's bedrock-runtime on-demand quotas are 0 and Anthropic models are "
            "additionally use-case gated, so a laptop can run the real graph without either. "
            "Set openai_base_url + openai_api_key and give the model tiers bare provider IDs "
            "(deepseek-chat). The provider MUST support function/tool calling: the graph binds "
            "tools and routes on AIMessage.tool_calls, so a model without it cannot book. "
            "'runtime' = bedrock-runtime Converse API via "
            "ChatBedrockConverse (the ADR-0010 default; inference-profile IDs, prompt caching, "
            "Guardrails). 'mantle' = the bedrock-mantle endpoint's OpenAI-compatible Chat "
            "Completions API via ChatOpenAI, authenticated with a short-lived Bedrock API key "
            "derived from the task role's own AWS credentials (no stored secret). The two surfaces "
            "have SEPARATE quotas: on an account whose bedrock-runtime on-demand quotas are 0 "
            "(dev, 2026-08-20: every model, non-adjustable, 'Too many tokens per day' on the first "
            "token) mantle still serves the same models. Model IDs differ: mantle takes bare IDs "
            "(qwen.qwen3-next-80b-a3b-instruct), never a us./global. inference profile."
        ),
    )
    bedrock_mantle_base_url: str = Field(
        default="",
        description=(
            "OpenAI-compatible base URL for bedrock_endpoint='mantle'. Empty derives "
            "https://bedrock-mantle.<aws_region>.api.aws/v1 from aws_region."
        ),
    )
    openai_base_url: str = Field(
        default="",
        description=(
            "Chat Completions base URL for bedrock_endpoint='openai' (e.g. "
            "https://api.deepseek.com). Required when that endpoint is selected — there is no "
            "sensible default, since the provider is the whole point of the setting."
        ),
    )
    openai_api_key: str = Field(
        default="",
        description=(
            "Vendor API key for bedrock_endpoint='openai'. Unlike 'mantle' (which mints a "
            "short-lived Bedrock bearer from the task role, storing nothing) this is a real "
            "stored secret — which is why 'openai' is local-dev only and never a deployed "
            "configuration."
        ),
    )
    # --- Additional providers, alongside the endpoint above ----------------------
    # `bedrock_endpoint` selects the DEFAULT provider and stays exactly as it was. These add
    # further providers that can be configured at the SAME time, so Bedrock does not have to be
    # given up to reach DeepSeek (or Anthropic, or OpenAI) — the per-tier overrides below route
    # each tier to whichever configured provider should serve it.
    #
    # Each entry is a full credential set, because that is the unit that is only ever correct
    # together: a base URL without its key, or a key pointing at the wrong host, is not a partial
    # configuration but a broken one. `configured_providers` reports which are complete.
    deepseek_api_key: str = Field(
        default="",
        description=(
            "DeepSeek API key, for the provider named 'deepseek'. Direct HTTPS to DeepSeek's own "
            "API — no AWS in the path. A real stored vendor secret, unlike the mantle endpoint "
            "which mints a short-lived bearer from the task role."
        ),
    )
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com",
        description="Chat Completions base URL for the 'deepseek' provider.",
    )
    anthropic_api_key: str = Field(
        default="",
        description=(
            "Anthropic API key, for the provider named 'anthropic' — the direct API, not Bedrock. "
            "Served over Anthropic's OpenAI-compatible Chat Completions surface so it shares the "
            "same client construction as every other non-AWS provider."
        ),
    )
    anthropic_base_url: str = Field(
        default="https://api.anthropic.com/v1",
        description="Chat Completions base URL for the 'anthropic' provider.",
    )
    openai_direct_api_key: str = Field(
        default="",
        description=(
            "OpenAI API key, for the provider named 'openai_direct'. Deliberately NOT "
            "`openai_api_key`: that one is the credential for the generic `bedrock_endpoint="
            "'openai'` path, which points at whatever `openai_base_url` names (DeepSeek today). "
            "Two different things that would otherwise collide on one name."
        ),
    )
    openai_direct_base_url: str = Field(
        default="https://api.openai.com/v1",
        description="Chat Completions base URL for the 'openai_direct' provider.",
    )

    model_provider_fast: str = Field(
        default="",
        description=(
            "Route the fast tier to a named provider ('deepseek', 'anthropic', 'openai_direct', "
            "'claude_cli', or 'default' / empty for whatever `bedrock_endpoint` selects). Empty "
            "keeps the existing behaviour exactly, which is why adding providers breaks nothing. "
            "'claude_cli' is LOCAL EVAL/DEV ONLY (refused outside a dev env): see claude_cli_*."
        ),
    )
    model_provider_deep: str = Field(
        default="",
        description="Route the deep tier to a named provider; see model_provider_fast.",
    )
    deepseek_model_fast: str = Field(default="deepseek-v4-flash", description="'deepseek' fast id.")
    deepseek_model_deep: str = Field(default="deepseek-v4-pro", description="'deepseek' deep id.")
    anthropic_model_fast: str = Field(default="", description="'anthropic' fast model id.")
    anthropic_model_deep: str = Field(default="", description="'anthropic' deep model id.")
    openai_direct_model_fast: str = Field(default="", description="'openai_direct' fast id.")
    openai_direct_model_deep: str = Field(default="", description="'openai_direct' deep id.")
    # The 'claude_cli' provider: Claude through the LOCAL Claude Code CLI (`claude -p`) on the
    # owner's own subscription, one subprocess per model call (brain/claude_cli_model.py). Not a
    # keyed provider (no key, no base URL, no network client in this process) and LOCAL EVAL/DEV
    # ONLY: `_claude_cli_local_only` refuses it in any deployed env.
    claude_cli_model_fast: str = Field(
        default="sonnet",
        description="'claude_cli' fast model (a CLI alias or full name). Local eval/dev only.",
    )
    claude_cli_model_deep: str = Field(
        default="sonnet",
        description="'claude_cli' deep model (a CLI alias or full name). Local eval/dev only.",
    )
    claude_cli_path: str = Field(
        default="claude",
        description="The Claude Code CLI the 'claude_cli' provider runs (a name on PATH or a path).",
    )
    claude_cli_timeout_seconds: float = Field(
        default=180.0,
        gt=0,
        le=1800,
        description="Wall-clock limit for one 'claude_cli' model call; past it the call fails.",
    )
    claude_cli_concurrency: int = Field(
        default=4,
        ge=1,
        le=32,
        description=(
            "How many 'claude_cli' CLIs may run at once in the process; a call past it waits. "
            "Bounds a long eval run to a few subprocesses on one subscription."
        ),
    )
    claude_cli_debug_dir: str = Field(
        default="",
        description=(
            "Where a failed 'claude_cli' call's raw CLI output is written, one JSON file per "
            "failed try; empty: <system temp dir>/concierge-claude-cli. Local eval/dev only."
        ),
    )

    reasoning_effort: str = Field(
        default="minimal",
        description=(
            "Reasoning effort for models that accept it (OpenAI's gpt-5 family). THIS IS A "
            "LATENCY CONTROL, and on the voice path it is the difference between working and "
            "not: measured live on 2026-09-15, one booking turn on `gpt-5-mini` took 21s at the "
            "provider's default effort and 2s at 'minimal'. The realtime agent then gave a "
            "delegation 20s (DEFAULT_DELEGATION_TIMEOUT_SECONDS, 45s since 2026-10-08) before "
            "it spoke its 'trouble reaching the booking system' recovery line, so the default "
            "effort put "
            "every single tool-backed turn just past the cliff — the brain answered correctly "
            "and nobody ever heard it. Defaults to 'minimal' because this is a booking "
            "concierge reading tool results aloud, not a model solving a problem: the thinking "
            "that matters is in the graph and the tools. Empty string omits the parameter "
            "entirely, for providers that reject it. DeepSeek accepts the field and IGNORES it "
            "(measured 2026-10-08: 73 reasoning tokens without it, 80 at 'minimal'); its control "
            "is `deepseek_thinking`."
        ),
    )
    deepseek_thinking: Literal["disabled", "enabled"] = Field(
        default="disabled",
        description=(
            "DeepSeek's own thinking switch, sent as `thinking: {type: ...}` on every request to "
            "DeepSeek and to no other provider (OpenAI-compatible providers reject unknown "
            "fields). Sent for the 'deepseek' provider, and for bedrock_endpoint='openai' when "
            "openai_base_url is DeepSeek's own host (deepseek_base_url's) — the one case where "
            "the default surface is that provider. THIS IS A LATENCY CONTROL, like "
            "reasoning_effort, which DeepSeek ignores: on 2026-10-08 a voice search for London "
            "from Brisbane ran six model rounds on deepseek-v4-flash, ~85% of their 30s was hidden "
            "reasoning, and the turn missed the voice delegation timeout with the right answer "
            "in hand. 'disabled' measured 0 reasoning tokens. 'enabled' restores the provider's "
            "default without a code change."
        ),
    )

    bedrock_max_tokens: int = Field(
        default=512,
        description=(
            "Cap on generated tokens per model call, all endpoints. A spoken reply is a few "
            "sentences; unbounded generation was the one term of the voice first-audio budget "
            "(docs/VOICE.md §5) nothing limited. Also what mantle reserves against its input-TPM "
            "quota per request, so keep it honest rather than generous."
        ),
    )
    bedrock_prompt_caching: bool = Field(
        default=True,
        description=(
            "Cache the static system+tools prefix (ADR-0010) — ~0.1x input price on reads and the "
            "TTFT lever the voice budget leans on. Disable only when debugging cache behaviour."
        ),
    )
    outbound_keepalive_seconds: float = Field(
        default=90.0,
        ge=60,
        le=120,
        description=(
            "How long an idle outbound connection to the model provider or to squoot_be is kept "
            "for the next request (brain-voice-warm-path FR-001/FR-002, A1). httpx's own default "
            "is 5 s, and push-to-talk turns are usually further apart than that, so nearly every "
            "voice turn opened a new connection and paid a TLS handshake before the model heard a "
            "word. 90 s outlasts the gateway's 30 s conversation idle limit and the usual gap "
            "between presses; the owner set the range at 60-120 s, and a value outside it is "
            "refused at startup. The bedrock-runtime surface keeps its connections until the far "
            "end closes them and has no expiry to set (A2): there, building its client once per "
            "process is what keeps them."
        ),
    )

    # --- Backend seam ------------------------------------------------------------
    use_stub_tools: bool = Field(
        default=True,
        description="P0/P1: back tools with stubs (booking endpoints don't exist yet — AI-D3).",
    )
    backend_base_url: str = Field(
        default="", description="squoot_be base URL (used when not stubbed)."
    )
    backend_timeout_seconds: float = Field(
        default=2.5,
        gt=0,
        description=(
            "Per-request bound on every backend call (FR-013). The default is at most HALF the "
            "voice turn budget (`voice_preload.py`'s 5.0s), because a backend slower than that "
            "leaves the caller hearing nothing — a turn that blows the budget is a worse failure "
            "than a tool that reports it could not reach the backend in time."
        ),
    )
    backend_write_timeout_seconds: float = Field(
        default=5.0,
        gt=0,
        description=(
            "Per-request bound on every backend WRITE request (NFR-001): the schedule check and "
            "the booking proposal, commit and release. Separate from the read bound because a "
            "write does real work on the backend, and a timeout that fires while the backend is "
            "still committing leaves the outcome unknown. Reads keep `backend_timeout_seconds`."
        ),
    )
    search_default_radius_km: Annotated[
        float, BeforeValidator(_coerce_search_default_radius_km)
    ] = Field(
        default=DEFAULT_SEARCH_RADIUS_KM,
        description=(
            "How far `search_providers` reaches around the caller's own position when they "
            "have not stated a distance, in km. A named AREA is not affected — the backend "
            "applies that place's own default (a suburb is narrower than a city) unless the "
            "caller stated one. Absent, malformed, non-positive or above the backend's 100 km "
            "maximum all resolve to the default rather than failing startup or sending a "
            "radius the backend refuses — see _coerce_search_default_radius_km."
        ),
    )

    taxonomy_cache_ttl_seconds: int = Field(
        default=3600,
        gt=0,
        description=(
            "How long `HttpBackend` keeps the category / treatment-type lists it read from "
            "squoot_be, per process. The lists are a seeded preset that changes on a deploy, not "
            "per caller, so an hour of staleness costs nothing and saves two backend reads on "
            "every category search."
        ),
    )
    coverage_cache_ttl_seconds: int = Field(
        default=600,
        gt=0,
        description=(
            "How long `HttpBackend` keeps squoot_be's coverage answers (the countries with "
            "bookable venues, and each one's cities), per process. Shorter than the taxonomy's "
            "hour because coverage moves with listings rather than deploys: a city whose first "
            "venue goes live should be findable from abroad within minutes, and the lists are "
            "cheap to re-read."
        ),
    )
    last_location_ttl_seconds: int = Field(
        default=3 * 24 * 3600,
        gt=0,
        description=(
            "How long the last device location a caller shared is remembered, so a turn with no "
            "live location (location permission off, or a client that did not send one) can still "
            "search near where they were. 3 days: long enough for 'book again tomorrow', short "
            "enough that a stale city is not searched weeks later. Stored per user, never in the "
            "message history."
        ),
    )

    voice_wait_line_after_seconds: float = Field(
        default=1.5,
        ge=0,
        description=(
            "How long a voice turn may go with no reply text before the brain sends its one short "
            "wait line (`say` event, voice-gateway-relay-only FR-021). 0 turns the wait line off."
        ),
    )
    voice_check_in_after_seconds: float = Field(
        default=30.0,
        ge=0,
        description=(
            "When a voice turn that is still working with no reply text gets its one check-in "
            "(`say` event), counted from the start of the turn, not from the wait line. One ack "
            "then one check-in, never more. 0 turns the check-in off."
        ),
    )

    history_load_timeout_seconds: float = Field(
        default=2.0,
        gt=0,
        description=(
            "How long the brain waits to read the conversation a voice call's first turn names "
            "(its `session_id`) from squoot_be, to load it as the thread's context "
            "(`api/thread_history.py`, squoot_AI #272). A read that fails or runs past this is "
            "logged by id and the turn runs as a new thread. Only used while history is on. Env "
            "CONCIERGE_HISTORY_LOAD_TIMEOUT_SECONDS."
        ),
    )

    repeat_ask_timeout_seconds: float = Field(
        default=3.0,
        gt=0,
        description=(
            "How long the brain waits for the model's own ask to repeat on a voice turn nothing was "
            "heard on (`X-Transcription-Failed`, voice-gateway-relay-only FR-024). When the model "
            "call fails or runs past this, the fixed sentence "
            "(`api/relay.py::ask_to_repeat_sentence`) is said instead."
        ),
    )

    voice_greeting_window_seconds: int = Field(
        default=30 * 60,
        gt=0,
        description=(
            "How long after a user's last voice call started the next call is not greeted "
            "(voice-gateway-relay-only FR-026): the brain greets the first turn of a call only "
            "when the user began no other call within this window, and each call start slides it. "
            "30 minutes, the gateway's old greeting window. Kept in Redis when `redis_url` is "
            "set, per process otherwise."
        ),
    )

    # --- Delegated auth (ADR-0013) -----------------------------------------------
    # The concierge sits behind squoot_be and is handed a delegation token, never the user's own
    # client token. These are deliberately NOT required in the non-dev fail-fast block below:
    # leaving the secret unset selects the dev verifier, and the startup guard in ``api.auth``
    # refuses to serve with that outside dev. One guard, one error, one place to look.
    delegation_token_secret: str = Field(
        default="",
        description=(
            "HS256 secret shared with squoot_be for delegation tokens. Distinct from every "
            "user-token secret (INV-009: this key must not mint anything outside this audience). "
            "Empty selects the unverified dev verifier, which cannot serve outside dev/test."
        ),
    )
    delegation_token_secret_previous: str = Field(
        default="",
        description=(
            "Previously-valid delegation secret, accepted alongside the current one during a "
            "rotation overlap so in-flight tokens are not invalidated mid-call. Clear it once the "
            "old secret's longest-lived token has expired."
        ),
    )
    delegation_token_issuer: str = Field(
        default="squoot-be",
        description="Expected 'iss'. Pinned so a squoot-client token can never satisfy this path.",
    )
    delegation_token_audience: str = Field(
        default="squoot-concierge",
        description="Expected 'aud'. Backend client tokens carry no audience claim at all.",
    )
    delegation_token_leeway_seconds: float = Field(
        default=30.0,
        description="Clock-skew tolerance on exp/nbf. Small: these tokens are short-lived.",
    )

    # --- Rate limiting (F1) -------------------------------------------------------
    # Per-principal, per-process. The effective cluster limit is this times the task count; a
    # shared limit belongs at squoot_be, the single public door (ADR-0013). See api/ratelimit.py.
    chat_rate_limit_per_minute: float = Field(
        default=30.0,
        description=(
            "Sustained /v1/chat turns per minute per user. Well above a human conversation pace "
            "(a turn takes seconds to read and answer), so it bounds a runaway client without "
            "being reachable by ordinary use. 0 disables rate limiting."
        ),
    )
    chat_rate_limit_burst: int = Field(
        default=10,
        description=(
            "How many turns may arrive back-to-back after an idle period. Booking conversations "
            "are bursty — several quick turns narrowing a slot, then a pause — so the depth is "
            "what keeps the limiter off the path of normal use."
        ),
    )

    # --- State / memory ----------------------------------------------------------
    redis_url: str = Field(
        default="",
        description=(
            "Redis URL for the LangGraph checkpointer. Empty falls back to an in-memory saver — "
            "dev only; a restart loses pending confirmations."
        ),
    )
    memory_database_url: str = Field(default="", description="Postgres for learned prefs (JSONB).")
    conversation_ttl_minutes: Annotated[int, BeforeValidator(_coerce_conversation_ttl_minutes)] = (
        Field(
            default=DEFAULT_CONVERSATION_TTL_MINUTES,
            description=(
                "How long persisted conversation state (the Redis checkpointer) survives without "
                "activity, in minutes (FR-008/FR-009). Default 1440 (24h, Assumption A4) — long "
                "enough to outlive a live conversation and any pending confirmation hold "
                "(hold_ttl_seconds, FR-011) while bounding the retained transcript footprint to "
                "roughly a day, rather than the unlimited retention a plain in-memory/no-TTL "
                "checkpointer would otherwise leave in place. Continued use extends the expiry "
                "(FR-010) — this is the window since the LAST turn, not since the conversation "
                "started. INV-003: absent, empty, or malformed values all resolve to this bounded "
                "default rather than to unlimited retention or a startup crash — see "
                "_coerce_conversation_ttl_minutes."
            ),
        )
    )
    history_token_budget: int = Field(
        default=20_000,
        description=(
            "Approximate token budget for a thread's kept conversation history (D1). Beyond it, "
            "the oldest whole turns are dropped from state — which bounds the prompt AND the Redis "
            "checkpoint, since LangGraph serialises the whole state every super-step. Set well "
            "above a real booking conversation so it never fires in normal use; when it does, that "
            "is a long-lived session worth knowing about. 0 disables trimming."
        ),
    )

    # --- Observability (Langfuse Cloud — SaaS over NAT, ADR-0011) ----------------
    # These three carry the Langfuse SDK's OWN env names rather than this class's ``CONCIERGE_``
    # prefix (``alias=`` overrides ``env_prefix``), so one set of keys copied from the Langfuse
    # project settings works for both this service and any SDK/CLI run beside it. ``env_prefix``
    # still applies to every other setting; ``populate_by_name`` keeps the Python field names
    # usable in ``Settings(langfuse_public_key=...)`` construction, which the tests rely on.
    langfuse_host: str = Field(
        default="https://cloud.langfuse.com",
        alias="LANGFUSE_BASE_URL",
        description="Langfuse endpoint (ADR-0011 — SaaS; no in-VPC collector). Region-specific: "
        "the US project is https://us.cloud.langfuse.com, not the EU default.",
    )
    langfuse_public_key: str = Field(default="", alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = Field(default="", alias="LANGFUSE_SECRET_KEY")
    trace_masking_enabled: Annotated[bool, BeforeValidator(_coerce_trace_masking_enabled)] = Field(
        default=True,
        description=(
            "Redact caller utterances and model output text on the trace EXPORT path before they "
            "reach Langfuse (FR-001/FR-006); structural data (tool names/order, latency, tokens, "
            "cost, session/user ids) is unaffected (FR-003). DEDICATED setting, deliberately not "
            "derived from `env`, `log_level`, or the langfuse_* keys (Assumption A3) — coupling "
            "PII posture to a general-purpose flag would let someone flip masking off by changing "
            "something unrelated. Defaults to masked (True): FR-004/INV-003 require an "
            "unconfigured, partially configured, or malformed environment to mask, so this field "
            "never raises on a bad value the way a plain `bool` field would — it only turns off "
            "for one of a small set of explicit, deliberate opt-out strings (false/0/no/off); "
            "everything else, including garbage input, resolves to masked. See "
            "_coerce_trace_masking_enabled. Disable only for local debugging (US4) — never in a "
            "deployed environment."
        ),
    )

    # --- Conversation log (concierge-pii-egress-controls FR-014…FR-020) ------------
    conversation_log_group: Annotated[
        str | None, BeforeValidator(_coerce_conversation_log_group)
    ] = Field(
        default=None,
        description=(
            "CloudWatch Logs log group that receives the conversation log: the caller's words, "
            "the assistant's words, and every tool call with its arguments and result, verbatim, "
            "one JSON record per event (observability/conversation_log.py). The ONE sink allowed "
            "to hold that text (FR-014) — application logs and Langfuse stay exactly as they are "
            "(FR-018). Read by BOTH services under the same name (the voice stage writes "
            "`voice/...` streams, the brain `agents/...`). The group, its encryption, its "
            "retention (30 days or less, FR-015) and its access policy belong to squoot_IaC; the "
            "task role may only create streams in it and put events, so this service never "
            "creates the group or sets retention. Unset, blank or not a valid group name means "
            "OFF (FR-016/INV-003) — see _coerce_conversation_log_group. Must not be set in "
            "production before the privacy policy discloses that conversations are recorded "
            "(FR-019)."
        ),
    )

    # --- Typed decision service (TypeSafe "System One" / Jev) --------------------
    # Deliberately NOT part of the keyed-provider registry above. That registry serves the brain's
    # tool-calling chat models, selected per `ModelTier`; this service generates no text and calls
    # no tools, so it is not a model tier and must not be reachable through `model_provider_*`.
    # It answers typed yes/no questions ABOUT text we have already generated — a judge, never an
    # author.
    typesafe_api_key: str = Field(
        default="",
        alias="TYPESAFE_API_KEY",
        description=(
            "TypeSafe API key for the typed decision service. Carries the SDK-NATIVE name with no "
            "`CONCIERGE_` prefix, exactly as the `langfuse_*` keys above do, and for the same "
            "reason: the vendor SDK reads `TYPESAFE_API_KEY` itself. Prefixing it would bind this "
            "field to a name the SDK never reads, so a deploy setting only the prefixed variable "
            "would produce a field that looks populated beside a client authenticating with "
            "nothing. Callers MUST pass this value to the client explicitly rather than relying "
            "on the SDK's ambient environment read, so there is exactly one binding. Empty "
            "selects a null client that decides nothing — see concierge.decisions."
        ),
    )
    typesafe_timeout_ms: int = Field(
        default=400,
        description=(
            "Per-call budget for a decision request, in milliseconds. Tight on purpose: a slow "
            "vendor must cost less than the turn it sits beside, and every failure — timeout "
            "included — degrades to 'no decision' rather than to a guess."
        ),
    )
    typesafe_judge_enabled: bool = Field(
        default=False,
        description=(
            "Enable the eval harness's calibrated judge assertions. Off by default: the judge is "
            "ADVISORY (it never folds into a scenario's pass/fail) and needs a real credentialed "
            "vendor call, so it stays opt-in exactly as the eval harness itself does."
        ),
    )

    # --- Golden-set judge (concierge-agent-parity FR-055…FR-058) -------------------
    # Eval-only: nothing in the services reads these.
    judge_provider: str = Field(
        default="",
        description=(
            "Who answers for the golden-set judge: 'claude_cli' (the local Claude Code CLI on the "
            "owner's subscription, no API key), 'openai_compatible' (an API-key endpoint, for CI "
            "later), or 'none' / empty for no judge."
        ),
    )
    judge_model: str = Field(
        default="",
        description="The judge's model; empty = 'opus' for claude_cli. Required otherwise.",
    )
    judge_max_tokens: int = Field(
        default=400,
        ge=64,
        le=4000,
        description="Reply budget for one judge verdict (openai_compatible only).",
    )
    judge_timeout_seconds: float = Field(
        default=180.0,
        gt=0,
        le=1800,
        description="Wall-clock limit for one judge call; a call past it is UNKNOWN.",
    )
    judge_cli_path: str = Field(
        default="claude",
        description="The Claude Code CLI the claude_cli judge runs (a name on PATH or a path).",
    )
    judge_base_url: str = Field(
        default="", description="openai_compatible only: the Chat Completions base URL."
    )
    judge_api_key: str = Field(default="", description="openai_compatible only: the API key.")

    # --- Write safety (ADR-0008) -------------------------------------------------
    read_only_mode: bool = Field(
        default=False,
        description="Global kill switch — refuse every side-effecting tool, no redeploy (FR-074).",
    )
    require_caller_pick: bool = Field(
        default=True,
        description=(
            "Refuse a booking or reschedule hold whose service or start time the caller neither "
            "tapped on a card nor named in their own words, and a waitlist join whose venue and "
            "service come from history alone, so the concierge never picks "
            "(`voice-gateway-relay-only` FR-031/FR-032). Env CONCIERGE_REQUIRE_CALLER_PICK. Off "
            "only to roll the guard back without a redeploy of code."
        ),
    )
    model_decides: bool = Field(
        default=False,
        description=(
            "The model decides the caller's intent and consent; code keeps only the hard safety "
            "rules (#286, ADR-0008 addendum 2026-12-02). On: voice turns use the deep tier, an "
            "open hold's answer is judged by a structured model verdict that code checks (hold "
            "id, the caller's own words, a stop-word tripwire) instead of the yes-word lists, "
            "the API's barge-in restate and short-question rules are skipped (the heard facts go "
            "to the model), the ask-first and caller-pick word checks are skipped (a held time "
            "must still come from a tool result, and the owner's usual-first rule still holds "
            "back a hold or join from history alone), and each turn's context carries the date, "
            "the time zone, the caller's first name and whether a location is shared. Env "
            "CONCIERGE_MODEL_DECIDES. Off: everything reads as before."
        ),
    )
    caller_memory_enabled: bool = Field(
        default=False,
        description=(
            "Prototype: give the model a small card of what the caller usually books, derived "
            "from their own booking history (brain/caller_memory.py), only when they granted the "
            "previous-bookings data consent. Env CONCIERGE_CALLER_MEMORY_ENABLED. Off: no card."
        ),
    )
    learned_preferences_enabled: bool = Field(
        default=False,
        description=(
            "Learned preferences (concierge-agent-parity Phase 1b): the concierge saves what the "
            "caller states about how they like to book, lists and forgets it on request, and "
            "puts it on the memory card, under the previous-bookings consent. Stored in Go "
            "(`/v1/me/concierge/preferences`). Env CONCIERGE_LEARNED_PREFERENCES_ENABLED. Off: "
            "no preference tool, rule or card line; read again whenever a preference tool runs."
        ),
    )
    spoken_replies_enabled: bool = Field(
        default=False,
        description=(
            "Spoken replies (the owner's voice-agent quality rules, k=20 reliability runs of "
            "2026-12-11): every caller-facing reply, text and voice alike, goes through a "
            "deterministic sanitizer that takes out markdown emphasis and turns a bullet or "
            "numbered list into one spoken sentence (brain/spoken.py); the prompt gains the "
            "spoken-style rules (at most 30 words, one question, at most three options, no "
            'markdown, times and prices as a person says them); and a reply that asks "shall I '
            'book it?" in prose instead of proposing the hold gets one corrective model pass. '
            "Env CONCIERGE_SPOKEN_REPLIES_ENABLED. Off: prompt and replies byte-identical to "
            "before."
        ),
    )
    reply_grounding_enabled: bool = Field(
        default=False,
        description=(
            "Prototype: a final reply that states a clock time or price no tool result or caller "
            "message contains gets one corrective model pass (brain/grounding.py). Env "
            "CONCIERGE_REPLY_GROUNDING_ENABLED. Off: replies go out as drafted."
        ),
    )
    suggestion_taps_enabled: bool = Field(
        default=False,
        description=(
            "A /v1/chat turn may name a concierge suggestion the caller tapped (`suggestion_id`): "
            "honoured only when the suggestion is the verified caller's own; its slot is "
            "re-checked and the brain restates it or says it is gone (concierge-agent-parity "
            "FR-030, FR-031). Env CONCIERGE_SUGGESTION_TAPS_ENABLED. Off: the field is ignored."
        ),
    )
    prompt_skills_enabled: bool = Field(
        default=False,
        description=(
            "Skills on demand: the system prompt carries the core rules plus only the rule "
            "groups the conversation's state needs (brain/skills.py). Env "
            "CONCIERGE_PROMPT_SKILLS_ENABLED. Off: every rule, every turn, as before."
        ),
    )
    worker_enabled: Annotated[bool, BeforeValidator(_coerce_worker_enabled)] = Field(
        default=False,
        description=(
            "Phase 2 kill switch for background routine jobs (concierge-agent-parity FR-021, "
            "FR-033). Off: every job is skipped before any model call. Only an explicit true "
            "turns it on; a malformed value reads as off. Env CONCIERGE_WORKER_ENABLED."
        ),
    )
    routine_daily_cap: Annotated[int, BeforeValidator(_cap_coercer(DEFAULT_ROUTINE_DAILY_CAP))] = (
        Field(
            default=DEFAULT_ROUTINE_DAILY_CAP,
            description=(
                "Most routine suggestions one user gets per local day (A2). 0 sends none. A "
                "malformed or negative value reads as the default. Env CONCIERGE_ROUTINE_DAILY_CAP."
            ),
        )
    )
    routine_weekly_cap: Annotated[
        int, BeforeValidator(_cap_coercer(DEFAULT_ROUTINE_WEEKLY_CAP))
    ] = Field(
        default=DEFAULT_ROUTINE_WEEKLY_CAP,
        description=(
            "Most routine suggestions one user gets per ISO week (A2). 0 sends none. A "
            "malformed or negative value reads as the default. Env CONCIERGE_ROUTINE_WEEKLY_CAP."
        ),
    )
    routine_quiet_start: Annotated[
        str, BeforeValidator(_clock_coercer(DEFAULT_ROUTINE_QUIET_START))
    ] = Field(
        default=DEFAULT_ROUTINE_QUIET_START,
        description=(
            "Start of quiet hours in the user's own time zone, HH:MM 24-hour (A2). No routine "
            "job runs inside them. Malformed reads as the default. Env "
            "CONCIERGE_ROUTINE_QUIET_START."
        ),
    )
    routine_quiet_end: Annotated[
        str, BeforeValidator(_clock_coercer(DEFAULT_ROUTINE_QUIET_END))
    ] = Field(
        default=DEFAULT_ROUTINE_QUIET_END,
        description=(
            "End of quiet hours in the user's own time zone, HH:MM 24-hour (A2). A start later "
            "than the end spans midnight. Malformed reads as the default. Env "
            "CONCIERGE_ROUTINE_QUIET_END."
        ),
    )
    routine_claim_ttl_seconds: Annotated[
        int,
        BeforeValidator(
            _cap_coercer(
                DEFAULT_ROUTINE_CLAIM_TTL_SECONDS,
                minimum=MIN_ROUTINE_CLAIM_TTL_SECONDS,
                maximum=MAX_ROUTINE_CLAIM_TTL_SECONDS,
            )
        ),
    ] = Field(
        default=DEFAULT_ROUTINE_CLAIM_TTL_SECONDS,
        description=(
            "How long a running routine job holds its claim, in seconds. Longer than the 60 s "
            "function timeout, so a duplicate never runs beside a live run; shorter than the "
            "360 s SQS visibility timeout minus that 60 s, so a run that died holding it has "
            "let go before SQS redelivers its message (FR-023). A finished job is remembered "
            "for 7 days. Malformed, or outside 61-299, reads as the default (240). Env "
            "CONCIERGE_ROUTINE_CLAIM_TTL_SECONDS."
        ),
    )
    routine_brain_timeout_seconds: Annotated[float, BeforeValidator(_brain_timeout)] = Field(
        default=DEFAULT_ROUTINE_BRAIN_TIMEOUT_SECONDS,
        description=(
            "How long one routine run's brain may take, in seconds, before the run fails and "
            "SQS retries it. Well under the 60 s Lambda function timeout, which the reads, the "
            "push and a cold start share. Malformed, 0 or below, or over 50 reads as the "
            "default (40). Env CONCIERGE_ROUTINE_BRAIN_TIMEOUT_SECONDS."
        ),
    )
    compact_tool_schemas_enabled: bool = Field(
        default=False,
        description=(
            "The model is bound each tool's compact description (tools/compact_schemas.py): same "
            "names, args, types and required-ness, shorter text. Env "
            "CONCIERGE_COMPACT_TOOL_SCHEMAS_ENABLED. Off: the tools' own descriptions, as before."
        ),
    )
    worker_queue_url: str = Field(
        default="",
        description=(
            "URL of the SQS agent-jobs queue the Lambda worker re-enqueues per-user jobs on when "
            "a domain event fans out (concierge-agent-parity FR-020, ADR-0015). Empty: an event "
            "that derives jobs fails its record (SQS retries it) rather than dropping them. Env "
            "CONCIERGE_WORKER_QUEUE_URL."
        ),
    )
    agents_config_secret_arn: str = Field(
        default="",
        description=(
            "ARN of the agents-config secret the Lambda worker loads into the environment at "
            "cold start (concierge-agent-parity T2.13, F15: Lambda has no ECS secrets[]). Read "
            "from the environment by concierge.config.secrets BEFORE Settings is built; declared "
            "here so the name is bound and documented. Empty: nothing is loaded. Env "
            "CONCIERGE_AGENTS_CONFIG_SECRET_ARN."
        ),
    )
    routine_service_secret: str = Field(
        default="",
        repr=False,
        description=(
            "Shared secret the background worker presents to squoot_be's concierge service routes "
            "(suggestion push; routine token once Go ships it) as X-Concierge-Service-Secret "
            "(companions/contracts.md §5-6, open question C2). Its own secret, never the voice "
            "one. Empty (the default): the HTTP pusher refuses to send. "
            "Env CONCIERGE_ROUTINE_SERVICE_SECRET."
        ),
    )
    routine_suggestion_id_key: str = Field(
        default="",
        repr=False,
        description=(
            "HMAC key a suggestion's id is derived with, from the job and the user "
            "(companions/contracts.md §1 step 4): a retry after a push rebuilds the same sg_ id, "
            "so Go dedupes the push. Empty (the default): a fresh random id per run, and a worker "
            "on the real backend refuses to start. Env CONCIERGE_ROUTINE_SUGGESTION_ID_KEY."
        ),
    )
    routine_scheduler_group: str = Field(
        default="",
        description=(
            "EventBridge Scheduler group the worker writes each user's one pending routine "
            "wake-up into (concierge-agent-parity FR-028, T2.7): the IaC "
            "'<prefix>-concierge-routines' group, the only one the worker role may write. Empty "
            "(the default): a worker on the real backend refuses to start; it never falls back "
            "to the AWS 'default' group. Env CONCIERGE_ROUTINE_SCHEDULER_GROUP."
        ),
    )
    routine_scheduler_target_arn: str = Field(
        default="",
        description=(
            "ARN of the agent-jobs SQS queue a wake-up schedule delivers its job to. Empty (the "
            "default): no scheduler is configured, and a worker on the real backend refuses to "
            "start rather than drop every wake-up. Env CONCIERGE_ROUTINE_SCHEDULER_TARGET_ARN."
        ),
    )
    routine_scheduler_role_arn: str = Field(
        default="",
        description=(
            "ARN of the IAM role EventBridge Scheduler assumes to send a wake-up job to the "
            "queue. Empty (the default): no scheduler is configured (as for the target). Env "
            "CONCIERGE_ROUTINE_SCHEDULER_ROLE_ARN."
        ),
    )
    model_decides_deep_timeout_seconds: float = Field(
        default=15.0,
        gt=0,
        description=(
            "With model_decides on: how long one deep-tier call may take before the fast tier "
            "answers instead. A fast-tier consent verdict never commits. Env "
            "CONCIERGE_MODEL_DECIDES_DEEP_TIMEOUT_SECONDS."
        ),
    )
    disabled_tools: str = Field(
        default="",
        description="Comma-separated tool names to disable individually (FR-074).",
    )
    hold_ttl_seconds: int = Field(
        default=300, description="Lifetime of a two-phase booking hold (~5 min, ADR-0008)."
    )

    # --- Voice (P3, ADR-0012) -----------------------------------------------------
    voice_enabled: bool = Field(
        default=False,
        description="Kill switch for the voice stage (FR-023). Default false: voice is opt-in "
        "and text is unaffected either way (INV-005).",
    )
    text_channel_enabled: bool = Field(
        default=True,
        description="The concierge text channel on the voice service (``concierge.textline``, "
        "2026-10-29): POST /v1/concierge/messages answers a typed message over its own HTTPS "
        "request with a streamed (SSE) reply, never through the voice line. Independent of the "
        "voice kill switch: with voice off and this on, /healthz stays 200 so the load balancer "
        "keeps the task for text, while /webrtc/offer still refuses (D4). Off answers 503 "
        "text_disabled. Env CONCIERGE_TEXT_CHANNEL_ENABLED.",
    )
    text_turn_timeout_seconds: float = Field(
        default=45.0,
        gt=0,
        description="How long one text-channel brain turn may run before the stream ends with "
        "error timeout (the voice delegation's bound).",
    )
    text_max_chars: int = Field(
        default=2000,
        gt=0,
        description="The longest typed message the text channel takes, in Unicode scalars after "
        "trimming; longer answers 422 too_long.",
    )
    voice_max_session_seconds: Annotated[int | None, BeforeValidator(_blank_as_none)] = Field(
        default=None,
        description="Max duration of a single voice session before it is ended with notice "
        "(FR-014/015). Unset or empty (the default since 2026-10-02) means no cap: the iOS app "
        "holds one push-to-talk session open for as long as it is foregrounded, and a cap only "
        "forced it to re-dial. The cap existed because squoot_be's admission lease was never "
        "renewed; voice_lease_heartbeat_seconds renews it now.",
    )
    voice_lease_heartbeat_seconds: float = Field(
        default=30.0,
        gt=0,
        description="How often each live voice session renews its squoot_be admission lease "
        "(POST {voice_capacity_release_url}/v1/voice/sessions/{session_id}/heartbeat). Also how "
        "soon a session on another task learns squoot_be evicted its lease for the same caller's "
        "newer session (newest line wins) and ends: within one interval. Must stay comfortably "
        "below squoot_be's VOICE_LEASE_TTL (960s in dev) so a failed heartbeat or two never lets "
        "a live session's lease lapse. squoot_be's CODE default TTL is 60s — an environment that "
        "leaves VOICE_LEASE_TTL unset needs this well under that, or every session ends at its "
        "first heartbeat. A 404 means the lease is gone (squoot_be also answers 404 when it has no "
        "heartbeat route, so it must be deployed first), and the session ends (reason lease_lost).",
    )
    brain_base_url: str = Field(
        default="",
        description="Base URL the voice bridge POSTs /v1/chat to (Cloud Map internal DNS).",
    )
    voice_stun_servers: str = Field(
        default="stun:stun.l.google.com:19302",
        description="Comma-separated STUN server URL(s) for the SmallWebRTC transport. "
        "STUN-only for MVP, no TURN (Assumption A1).",
    )
    voice_release_tail_seconds: float = Field(
        default=0.12,
        ge=0,
        le=0.5,
        description="CONCIERGE_VOICE_RELEASE_TAIL_SECONDS: how long the push-to-talk gate stays "
        "open after the caller lets go, for their last words still behind the jitter buffer "
        "(transport/turn_signal.py RELEASE_TAIL_SECONDS, U2, audit 2026-10-14). The commit, and so "
        "every reply, waits for it. Zero commits on the release message itself; at most half a "
        "second, past which it is reply latency rather than lost words.",
    )
    voice_realtime_wait_ack_after_seconds: float = Field(
        default=15.0,
        description="Realtime path only: how long an ask_the_concierge delegation may run before "
        "the caller is told, once, that it is still going (transport/realtime.py) — one ack then "
        "silence, so a longer delegation timeout never adds a third utterance. The prompt keeps "
        "the agent quiet during a tool call, so without this a 15s brain turn (dev, 2026-10-06) "
        "was 15s of silence. Zero or less disables.",
    )
    voice_realtime_wait_ack_phrases: tuple[str, ...] = Field(
        default=(
            "Still working on it — no worries, it's all going well, nearly done.",
            "Thanks for bearing with me — almost there.",
            "Still on it, everything's fine — just a moment more.",
            "Still processing — all good, nearly done.",
            "Nearly there — thanks for waiting.",
        ),
        description="The pool the realtime wait ack is drawn from, one per delegation, from a "
        "no-repeat bag. Statements about the WAIT, never about the work or its result "
        "(FR-019/INV-001): the agent speaks one exactly as written. Empty disables.",
    )
    voice_realtime_opening_ack_phrases: tuple[str, ...] = Field(
        default=(
            "Hi {name} — sure, I'm on it.",
            "Hi {name}, sure — one moment while I look into that.",
            "Hi {name}! On it — just a moment.",
        ),
        description="Realtime path only: said at once when a conversation's first delegation "
        "comes from a reply that said nothing, so the caller is greeted and acknowledged within "
        "about two seconds of letting go (transport/realtime.py). The greeting cue only asks the "
        "model to speak before its tool call, and on dev (2026-10-07) it did not. {name} is the "
        "caller's first name, or 'there'. About the wait, never the work (FR-019/INV-001). "
        "Empty disables.",
    )
    voice_realtime_input_transcription_model: Annotated[
        str | None, BeforeValidator(_blank_as_none)
    ] = Field(
        default="gpt-4o-transcribe",
        description="Realtime path only: the model OpenAI transcribes the caller's own audio with "
        "(session audio.input.transcription, transport/pipeline.py). Without it the vendor sends "
        "no input transcript, so the client never gets a `user-transcription` message (the app's "
        "chat cannot show what the caller said) and submit_gate_answer has no verbatim words to "
        "send the gate, so every spoken gate answer is asked again. gpt-4o-transcribe rather than "
        "gpt-4o-mini-transcribe since 2026-10-09: on a live call the mini model garbled short "
        "push-to-talk turns ('quarter past nine' came out as nonsense), and this transcript is "
        "what the confirm gate reads. Empty disables.",
    )
    voice_realtime_input_transcription_language: Annotated[
        str | None, BeforeValidator(_blank_as_none)
    ] = Field(
        default="en",
        description="Realtime path only: the ISO-639-1 language OpenAI transcribes the caller in "
        "(session audio.input.transcription.language). Unset, the transcription model guesses "
        "per turn, and on dev (2026-10-08) short answers like 'yes, please book it' came back as "
        "Polish- and Russian-looking gibberish while the realtime model heard them fine. Voice is "
        "English-only. Empty lets the model guess again.",
    )
    voice_realtime_input_transcription_prompt: Annotated[
        str | None, BeforeValidator(_blank_as_none)
    ] = Field(
        default="Squoot",
        description="Realtime path only: context for the transcription model (session "
        "audio.input.transcription.prompt; free text for the gpt-4o transcribe models). Domain "
        "context only, never sample answers: this transcript is what submit_gate_answer sends the "
        "gate, "
        "so a prompt naming a word the confirm gate accepts (brain/graph.py _AFFIRMATIVE) could "
        "turn a noisy press into a consent. THE BRAND WORD ALONE BY DEFAULT since 2026-10-27: "
        "the model does not know it, and 'Hey Squoot' came back as 'He is gut.'. A longer prompt "
        "was unset on 2026-10-19 because the model returned it as the caller's words (dev "
        "2026-10-14, a 0.6s press transcribed to the prompt's 191 characters, shown in the app); "
        "a one-word echo is dropped whole (realtime.py R9). On 2026-10-15, with that prompt on, "
        "9 of 13 turns on two calls came back with no words of the caller's. Empty sends none.",
    )
    voice_connect_greeting: str = Field(
        default="",
        description="Spoken the moment a voice session connects, before any reasoning occurs "
        "(FR-017, voice-concurrency-control #22) — queued directly onto the pipeline task, never "
        "routed through the brain, so it would play even when the brain is unavailable. "
        "EMPTY BY DEFAULT: the caller opens every conversation, so the concierge does not speak "
        "into a call nobody has said anything on yet. A greeting also cost the caller a beat "
        "before they could start, and answered a question they had not asked. The client shows a "
        "visual cue that the line is live instead, which is what the ~1s first-audio budget "
        "(docs/VOICE.md §5, SC-008) was really protecting. Set a phrase to turn speech back on.",
    )
    voice_max_concurrent_sessions: int = Field(
        default=90,
        description="Per-instance maximum of live voice sessions. PUBLISHED for dashboards/scaling "
        "(FR-022) and ALSO enforced by this process's own admission control (F1): each session "
        "holds a WebRTC peer connection, its own Silero VAD model, and a metered OpenAI Realtime "
        "vendor stream, so the bound is real resources rather than a policy. Identity-free by "
        "design — the transport never denies on the basis of who is calling (INV-001/INV-014); "
        "per-user fairness belongs at squoot_be, where identity is authoritative (ADR-0013). "
        "Fleet-wide admission stays squoot_be's job. Default 90 is the mid-point of Assumption "
        "A2's measured push-to-talk estimate (90-100/instance, dev-machine figures); re-tune once "
        "FR-020's load test lands. 0 disables the cap.",
    )
    voice_metrics_emit_interval_seconds: float = Field(
        default=30.0,
        description="How often the active/max/refused capacity signal is republished even when "
        "nothing has changed (FR-021, TC-023), so a steady plateau of sessions is distinguishable "
        "from a dead emitter. Independent of the duration cap or any per-session timing.",
    )
    voice_drain_timeout_seconds: float = Field(
        default=930.0,
        description="How long a shutting-down instance waits for in-progress voice sessions to "
        "end before terminating anyway (FR-026, A6). When voice_max_session_seconds is set this "
        "must stay at or above it, so the wait never cuts off exactly the long calls it exists "
        "to protect (930s was the old 900s cap plus 30s of slack). With no cap, a session the app "
        "holds open never ends on its own, so a deploy waits this full bound and then ends "
        "whatever is still live with reason shutdown.",
    )
    voice_connect_timeout_seconds: float = Field(
        default=15.0,
        gt=0,
        description="How long a new voice session may wait for its media path before it is "
        "ended. A caller whose connection never arrives cannot be heard hanging up, so without "
        "this bound the session holds their only lease until Pipecat's own 60s timeout, and every "
        'retry in between reads "Voice is busy". Matches the iOS client\'s 15s readiness wait.',
    )
    voice_grace_window_seconds: float = Field(
        default=120.0,
        gt=0,
        description="FR-065: how long a call whose media path went down (a close with no hang-up, "
        "or an accepted restart offer) stays alive for the client to restart it on the same call "
        "before it ends with the close cause grace_expired. A late restart offer can hold the call "
        "up to 10s past the offer, never past this length plus 10s. The lease keeps being renewed "
        "(voice_lease_heartbeat_seconds) and any open booking hold is untouched throughout. Read "
        "per call. Env CONCIERGE_VOICE_GRACE_WINDOW_SECONDS.",
    )
    voice_capacity_release_url: str = Field(
        default="",
        description="Base URL for squoot_be's voice capacity release endpoint "
        "(voice-concurrency-control FR-012/FR-014, transport/capacity.py — "
        "POST {url}/v1/voice/sessions/{session_id}/end). Empty (the default) falls back to "
        "NullCapacityReporter: a session end is never reported, and capacity for it only "
        "reclaims via squoot_be's own expiry-based reclamation (FR-013) — exactly like an "
        "unconfigured redis_url falls back to an in-memory checkpointer. squoot_be's "
        "internal/voice module now EXISTS and serves this endpoint, so a deployed environment "
        "MUST set this: leaving it empty means a session's slot is never returned, and with "
        "VOICE_MAX_PER_CALLER=1 the caller is refused (503 at_capacity/caller_limit, surfaced "
        "in iOS as 'Voice is busy right now') until the lease lapses on its own.",
    )
    voice_service_secret: str = Field(
        default="",
        description="Shared secret authenticating THIS service to squoot_be's voice endpoints, "
        "presented as the X-Voice-Service-Secret header on the capacity-release call "
        "(squoot_be internal/voice/serviceauth.go). Deliberately NOT the Authorization header: "
        "that one is reserved for a user's bearer token, and the release call has no user — it "
        "is this service reporting on a session it already holds. Distinct from "
        "voice_permission_secret so rotating one never touches the other; squoot_be must hold "
        "the SAME value in its VOICE_SERVICE_SECRET. Empty means the release call goes out "
        "unauthenticated and squoot_be answers 401, so capacity would only reclaim on expiry.",
    )
    history_enabled: bool = Field(
        default=False,
        description="Concierge chat history (`concierge-chat-history`, squoot #1526): the voice "
        "service records each client turn and each concierge reply to squoot_be "
        "(POST /v1/voice/conversations/messages, X-Voice-Service-Secret), titles a new "
        "conversation after its first exchange, and continues one named by "
        "X-Voice-Continue-Conversation. OFF by default (INV-003): with it off nothing is "
        "recorded, no record call is made and the continue header is ignored. On in dev, and "
        "never in production before the privacy policy discloses that conversations are kept "
        "(INV-003, A6). Reaches squoot_be at history_backend_url, with voice_service_secret. "
        "squoot_be keeps a conversation 90 days from its last message, which is this store's "
        "expiry (squoot_AI INV-004). Env CONCIERGE_HISTORY_ENABLED.",
    )
    voice_permission_secret: str = Field(
        default="",
        description="Shared HS256 secret verifying the delegated-admission permission artifact "
        "squoot_be mints (voice-concurrency-control FR-001/FR-009/FR-010, transport/permission.py). "
        "Required in non-dev whenever voice is enabled — the offer endpoint fails closed with no "
        "secret configured, exactly like a missing vendor key. Cross-repo: squoot_be must be "
        "provisioned with the SAME secret (Secrets Manager, matching every other shared "
        "cross-service secret in this platform); the exact key-distribution mechanism is a joint "
        "decision, flagged in references.md.",
    )

    # --- Realtime voice front (FR-002/FR-020, ADR-0014) --------------------------
    # The speech-to-speech "fast agent" front — the only voice pipeline since the
    # STT->brain->TTS cascade (ADR-0012) was removed on 2026-10-12. Deliberately a THIRD
    # credential name, distinct from BOTH brain credentials: `openai_api_key` is a DeepSeek key in this deployment (`openai_base_url`
    # points at https://api.deepseek.com, for bedrock_endpoint='openai'), and
    # `openai_direct_api_key` feeds the brain's per-tier `model_provider_fast/deep` routing to
    # the 'openai_direct' provider. Reusing either name would silently repoint a brain
    # credential the moment the realtime vendor was configured (FR-020). Per this repo's
    # documented rule, an env var only exists if a Settings field reads it — hence this section.
    realtime_api_key: str = Field(
        default="",
        description=(
            "OpenAI Realtime API key — a real stored vendor secret, and its OWN name (FR-020): "
            "NOT `openai_api_key` (that one is a DeepSeek key on this deployment, feeding "
            "bedrock_endpoint='openai') and NOT `openai_direct_api_key` (the brain's direct-"
            "OpenAI provider credential for model_provider_fast/deep routing). Configuring this "
            "must never touch either brain credential or any brain base URL."
        ),
    )
    realtime_base_url: str = Field(
        default="",
        description=(
            "Base URL for the OpenAI Realtime API. Empty (the default) selects the vendor's own "
            "default endpoint (https://api.openai.com/v1/realtime) — same empty-string-means-"
            "vendor-default convention as bedrock_mantle_base_url. Independent of "
            "openai_base_url, which is the brain's Chat Completions URL for bedrock_endpoint="
            "'openai' (DeepSeek today)."
        ),
    )
    realtime_model: str = Field(
        default="gpt-realtime-2.1",
        description="OpenAI Realtime model id (ADR-0014, docs/adr/0014-realtime-fast-agent-"
        "front.md). Overridable via env if the vendor renames/replaces it.",
    )
    realtime_rotate_after_seconds: Annotated[float | None, BeforeValidator(_blank_as_none)] = Field(
        default=3000.0,
        gt=0,
        description="How long one OpenAI Realtime session may run before the voice service "
        "replaces it, silently, at the next quiet moment (transport/realtime.py). OpenAI ends "
        "a Realtime session after 60 minutes (`session_expired`); the 50-minute default "
        "leaves ten minutes to find a moment when the caller is not holding, the bot is not "
        "speaking and no delegation is running. The session's own expires_at, when the "
        "vendor reports one, pulls this earlier. Unset or empty disables scheduled rotation; "
        "a vendor session that ends on its own is still replaced.",
    )

    @model_validator(mode="after")
    def _drain_timeout_at_or_above_session_cap(self) -> Self:
        """A6: a shorter drain bound would cut off exactly the long calls it exists to protect.

        Only checked when a cap is set: an uncapped session has no length to compare against."""
        if self.voice_max_session_seconds is None:
            return self
        if self.voice_drain_timeout_seconds < self.voice_max_session_seconds:
            raise ValueError(
                "CONCIERGE_VOICE_DRAIN_TIMEOUT_SECONDS "
                f"({self.voice_drain_timeout_seconds}) must be >= "
                f"CONCIERGE_VOICE_MAX_SESSION_SECONDS ({self.voice_max_session_seconds}) — "
                "A6: a shorter drain bound would cut off exactly the long calls it protects"
            )
        return self

    @model_validator(mode="after")
    def _claude_cli_local_only(self) -> Self:
        """The 'claude_cli' model provider runs a local CLI on a personal subscription: an eval
        and local-dev tool, never a deployed configuration."""
        chosen = [
            var
            for var, value in (
                ("CONCIERGE_MODEL_PROVIDER_FAST", self.model_provider_fast),
                ("CONCIERGE_MODEL_PROVIDER_DEEP", self.model_provider_deep),
            )
            if value.strip() == "claude_cli"
        ]
        if chosen and self.is_production_like:
            raise ValueError(
                f"{', '.join(chosen)}='claude_cli' is local eval/dev only; refused for "
                f"env={self.env!r}"
            )
        return self

    def claude_cli_model(self, tier: ModelTier) -> str:
        """The 'claude_cli' provider's model on ``tier``."""
        model = self.claude_cli_model_fast if tier is ModelTier.FAST else self.claude_cli_model_deep
        return model.strip()

    _JUDGE_PROVIDERS = ("claude_cli", "openai_compatible")

    @model_validator(mode="after")
    def _judge_provider_complete(self) -> Self:
        """FR-056: a judge that is named is usable, or the settings refuse to load, naming the
        missing variable. (Whether the CLI is installed is checked where the judge is built.)"""
        name = self.judge_provider.strip()
        if name in ("", "none"):
            return self
        if name not in self._JUDGE_PROVIDERS:
            raise ValueError(
                f"CONCIERGE_JUDGE_PROVIDER={name!r} is not one of claude_cli, openai_compatible, "
                "none"
            )
        if name == "openai_compatible":
            missing = [
                var
                for var, value in (
                    ("CONCIERGE_JUDGE_MODEL", self.judge_model),
                    ("CONCIERGE_JUDGE_BASE_URL", self.judge_base_url),
                    ("CONCIERGE_JUDGE_API_KEY", self.judge_api_key),
                )
                if not value.strip()
            ]
            if missing:
                raise ValueError(f"judge provider 'openai_compatible' needs {', '.join(missing)}")
        return self

    @property
    def judge_model_id(self) -> str:
        """The judge's model: as configured, else 'opus' for claude_cli."""
        if self.judge_model.strip():
            return self.judge_model.strip()
        return "opus" if self.judge_provider.strip() == "claude_cli" else ""

    @property
    def is_production_like(self) -> bool:
        """True outside local dev/test — where required config must be present, not defaulted."""
        return self.env.lower() not in {"dev", "test", "local"}

    @property
    def disabled_tool_names(self) -> frozenset[str]:
        """Parsed ``disabled_tools`` (FR-074)."""
        return frozenset(name.strip() for name in self.disabled_tools.split(",") if name.strip())

    @property
    def delegation_token_secrets(self) -> tuple[str, ...]:
        """Signing secrets to accept, current first — empty when no real verification is configured.

        Ordered so the common case (a token signed with the current secret) validates on the first
        HMAC and the rotation fallback costs nothing once the overlap window closes.
        """
        return tuple(
            secret
            for secret in (self.delegation_token_secret, self.delegation_token_secret_previous)
            if secret
        )

    @property
    def voice_stun_server_urls(self) -> tuple[str, ...]:
        """Parsed ``voice_stun_servers`` — trims whitespace, drops empties (Assumption A1)."""
        return tuple(url.strip() for url in self.voice_stun_servers.split(",") if url.strip())

    @model_validator(mode="after")
    def _require_non_dev_values(self) -> Self:
        """Fail fast in non-dev when required values are missing (FR-080).

        Dev keeps working with empty values so the scaffold, tests, and CI import without AWS.
        """
        if not self.is_production_like:
            return self

        missing = [
            name
            for name, value in (
                ("CONCIERGE_BEDROCK_MODEL_FAST", self.bedrock_model_fast),
                ("CONCIERGE_BEDROCK_MODEL_DEEP", self.bedrock_model_deep),
                ("CONCIERGE_REDIS_URL", self.redis_url),
            )
            if not value
        ]
        if not self.use_stub_tools and not self.backend_base_url:
            missing.append(
                "CONCIERGE_BACKEND_BASE_URL (needed when CONCIERGE_USE_STUB_TOOLS=false)"
            )
        if self.voice_enabled:
            missing.extend(
                f"{name} (needed when CONCIERGE_VOICE_ENABLED=true)"
                for name, value in (
                    ("CONCIERGE_REALTIME_API_KEY", self.realtime_api_key),
                    ("CONCIERGE_BRAIN_BASE_URL", self.brain_base_url),
                    ("CONCIERGE_VOICE_PERMISSION_SECRET", self.voice_permission_secret),
                )
                if not value
            )
        if missing:
            raise ValueError(
                f"missing required configuration for env={self.env!r}: {', '.join(missing)}"
            )
        return self

    # Providers that need a stored vendor key: field stems for key/base_url/models.
    _KEYED_PROVIDERS = ("deepseek", "anthropic", "openai_direct")

    @property
    def configured_providers(self) -> tuple[str, ...]:
        """Named providers whose credentials are complete, plus 'default'.

        'default' is whatever ``bedrock_endpoint`` selects and is always present — it needs no
        stored key on the AWS surfaces, and validates its own credential on the openai one. A
        keyed provider counts as configured only when it has BOTH a key and a base URL, so a
        half-filled environment reports as absent rather than failing at the first turn.
        """
        found = ["default"]
        found.extend(
            name
            for name in self._KEYED_PROVIDERS
            if getattr(self, f"{name}_api_key") and getattr(self, f"{name}_base_url")
        )
        return tuple(found)

    def provider_for(self, tier: ModelTier) -> str:
        """The provider name serving ``tier`` — its override, else 'default'."""
        override = (
            self.model_provider_fast if tier is ModelTier.FAST else self.model_provider_deep
        ).strip()
        return override or "default"

    def provider_credentials(self, name: str, tier: ModelTier) -> tuple[str, str, str]:
        """``(model_id, base_url, api_key)`` for a keyed provider, validated as a set.

        Raises ValueError rather than returning a partial set: an unusable provider must fail
        where it is selected, naming the missing variable, not at the first model call.
        """
        if name not in self._KEYED_PROVIDERS:
            raise ValueError(
                f"unknown model provider {name!r}; configured: {', '.join(self.configured_providers)}"
            )
        api_key = str(getattr(self, f"{name}_api_key"))
        base_url = str(getattr(self, f"{name}_base_url"))
        suffix = "fast" if tier is ModelTier.FAST else "deep"
        model_id = str(getattr(self, f"{name}_model_{suffix}"))
        missing = [
            f"CONCIERGE_{name.upper()}_{part}"
            for part, value in (("API_KEY", api_key), ("BASE_URL", base_url))
            if not value
        ]
        if not model_id:
            missing.append(f"CONCIERGE_{name.upper()}_MODEL_{suffix.upper()}")
        if missing:
            raise ValueError(
                f"model provider {name!r} is selected for the {tier} tier but incomplete — "
                f"set {', '.join(missing)}"
            )
        return model_id, base_url.rstrip("/"), api_key

    def model_id(self, tier: ModelTier) -> str:
        """Resolve a tier to its configured Bedrock model ID (an inference profile on the runtime
        endpoint, a bare model ID on mantle)."""
        return self.bedrock_model_fast if tier is ModelTier.FAST else self.bedrock_model_deep

    def mantle_base_url(self) -> str:
        """The OpenAI-compatible base URL for the mantle endpoint (explicit or region-derived)."""
        return (
            self.bedrock_mantle_base_url.rstrip("/")
            or f"https://bedrock-mantle.{self.aws_region}.api.aws/v1"
        )

    @property
    def permitted_egress_hosts(self) -> frozenset[str]:
        """FR-024/INV-005: the enumerable set of hosts caller data may reach.

        D-6a: an **enumerated allowlist**, not "backend and vendors only" — that wording
        contradicted the already-shipped `concierge-pii-egress-controls` (#77), which also sends
        caller data to the trace collector (under masking) and to the conversation/learned-
        preference stores. The six categories named in
        `_spec/features/concierge-real-backend-access/specification.md` § "The permitted
        destinations" (the sixth, the conversation log, added by spec amendment 2026-10-07) are
        exactly the branches below — nothing here may be widened to "and
        vendors" without a spec amendment, and INV-005 requires this be computed FROM
        configuration, not hand-copied into a test fixture.
        """
        hosts: set[str] = set()

        # The backend front door.
        if self.backend_base_url:
            hosts.add(_hostname_of(self.backend_base_url))

        # The configured model vendors — every provider `configured_providers` reports, plus
        # 'runtime' (bedrock-runtime Converse, which needs no explicit base_url — AWS SDK-resolved
        # from aws_region) and 'mantle' (always reachable regardless of `bedrock_endpoint`,
        # since per-tier routing can select it even when it is not the default).
        hosts.add(f"bedrock-runtime.{self.aws_region}.amazonaws.com")
        hosts.add(_hostname_of(self.mantle_base_url()))
        if self.bedrock_endpoint == "openai" and self.openai_base_url:
            hosts.add(_hostname_of(self.openai_base_url))
        for name in self._KEYED_PROVIDERS:
            if name in self.configured_providers:
                hosts.add(_hostname_of(str(getattr(self, f"{name}_base_url"))))

        # The trace collector (Langfuse Cloud, ADR-0011), under the masking #77 established.
        if self.langfuse_public_key and self.langfuse_secret_key:
            hosts.add(_hostname_of(self.langfuse_host))

        # The conversation store (the LangGraph Redis checkpointer).
        if self.redis_url:
            hosts.add(_hostname_of(self.redis_url))

        # The learned-preference store.
        if self.memory_database_url:
            hosts.add(_hostname_of(self.memory_database_url))

        # The conversation log (`concierge-pii-egress-controls` FR-014), only when a group is
        # configured: it is off otherwise and nothing is sent. Region-resolved by the AWS SDK the
        # same way bedrock-runtime above is.
        if self.conversation_log_group:
            hosts.add(f"logs.{self.aws_region}.amazonaws.com")

        # The client's concierge history (`concierge-pii-egress-controls` FR-014, amended
        # 2026-10-19): squoot_be again, at the base the voice service reaches it by, and only
        # while history is on.
        if self.history_enabled and self.history_backend_url:
            hosts.add(_hostname_of(self.history_backend_url))

        return frozenset(host for host in hosts if host)

    @property
    def history_backend_url(self) -> str:
        """The squoot_be base URL history is recorded to and read from: the voice service's own
        (``voice_capacity_release_url``, the only squoot_be URL a voice task is given), else the
        tools' ``backend_base_url``. Empty means history cannot be reached and stays off."""
        return (self.voice_capacity_release_url or self.backend_base_url).rstrip("/")

    def is_permitted_egress_host(self, host: str) -> bool:
        """Membership check FR-024 enforces: is ``host`` one of the enumerated destinations.

        A plain ``in`` against `permitted_egress_hosts` — kept as a named method because the call
        site (a request about to leave the process) is a clearer place to read "is this allowed"
        than a set-membership expression repeated at every egress point.
        """
        return host in self.permitted_egress_hosts


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()
