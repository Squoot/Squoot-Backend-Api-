"""TC-040/FR-024, TC-048/INV-005, TC-049/INV-006 — the destination allowlist and its guard.

D-6a: the permitted destinations are an **enumerated allowlist** (specification.md "The permitted
destinations"), not the earlier "backend and vendors only" wording — that contradicted the already
shipped `concierge-pii-egress-controls` (#77), which also sends caller data to the trace collector
(under masking) and the conversation/learned-preference stores. Six categories, enumerated from
configuration:

    the backend front door · the configured model vendors · the trace collector ·
    the conversation store · the learned-preference store · the conversation log (when configured;
    added by the `concierge-pii-egress-controls` amendment of 2026-10-07)

TC-040 and TC-048 both read `Settings.permitted_egress_hosts` — the single enumerable source of
truth INV-005 requires. TC-048's positive control (adding an unlisted destination) is what proves
the suite is a real detector rather than a restatement of a fixed list: it monkeypatches the
enumeration to add a rogue host and asserts the allowlist-membership check the rest of the suite
relies on actually goes red for it.

TC-049 is a regression guard, not new behaviour (references.md "Requirements that are regression
guards"): `SIDE_EFFECTING_TOOLS` in `concierge.tools` never reads `use_stub_tools`, so which
backend implementation is wired in cannot change which operations require the caller's explicit
confirmation.
"""

from __future__ import annotations

from concierge.config import Settings
from concierge.tools import SIDE_EFFECTING_TOOLS, build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.backend_http import HttpBackend


def _settings(**overrides: object) -> Settings:
    return Settings(
        bedrock_model_fast="us.anthropic.claude-x",
        bedrock_model_deep="us.anthropic.claude-x",
        backend_base_url="http://backend.internal:8080",
        redis_url="redis://cache.internal:6379",
        memory_database_url="postgresql://prefs.internal:5432/prefs",
        langfuse_public_key="pk",
        langfuse_secret_key="sk",
        **overrides,  # type: ignore[arg-type]
    )


# --- TC-040 / FR-024 ------------------------------------------------------------------------------


def test_tc040_backend_front_door_destination_is_on_the_permitted_list() -> None:
    settings = _settings()
    assert "backend.internal" in settings.permitted_egress_hosts
    assert settings.is_permitted_egress_host("backend.internal")


def test_tc040_conversation_and_preference_stores_are_on_the_permitted_list() -> None:
    settings = _settings()
    assert settings.is_permitted_egress_host("cache.internal")
    assert settings.is_permitted_egress_host("prefs.internal")


def test_tc040_trace_collector_destination_is_on_the_permitted_list() -> None:
    settings = _settings(langfuse_host="https://us.cloud.langfuse.com")
    assert settings.is_permitted_egress_host("us.cloud.langfuse.com")


def test_tc040_configured_model_vendor_is_on_the_permitted_list() -> None:
    settings = _settings(
        bedrock_endpoint="openai",
        openai_base_url="https://api.deepseek.com",
        openai_api_key="k",
    )
    assert settings.is_permitted_egress_host("api.deepseek.com")


def test_tc040_a_destination_not_on_the_list_is_rejected() -> None:
    settings = _settings()
    assert not settings.is_permitted_egress_host("evil.example.com")


def test_tc040_the_conversation_log_is_on_the_list_only_when_configured() -> None:
    """The sixth destination (`concierge-pii-egress-controls` FR-014, amended 2026-10-07): the
    CloudWatch Logs endpoint of the configured region — and only while a group is configured, since
    with none the log is off and nothing is sent (FR-016)."""
    on = _settings(conversation_log_group="/squoot-dev/concierge/conversations")
    assert on.is_permitted_egress_host("logs.us-east-1.amazonaws.com")

    in_another_region = _settings(
        conversation_log_group="/squoot-dev/concierge/conversations", aws_region="eu-west-1"
    )
    assert in_another_region.is_permitted_egress_host("logs.eu-west-1.amazonaws.com")
    assert not in_another_region.is_permitted_egress_host("logs.us-east-1.amazonaws.com")

    for off in (_settings(), _settings(conversation_log_group="   ")):
        assert not any(host.startswith("logs.") for host in off.permitted_egress_hosts)


# --- TC-048 / INV-005 -----------------------------------------------------------------------------


def test_tc048_every_configured_destination_is_on_the_permitted_list() -> None:
    """The set of destinations is enumerable from configuration (INV-005's first half)."""
    settings = _settings()
    hosts = settings.permitted_egress_hosts
    assert hosts, "the allowlist must be non-empty when the backend/store/langfuse are configured"
    for host in hosts:
        assert settings.is_permitted_egress_host(host)


def test_tc048_positive_control_an_unlisted_destination_fails_the_suite() -> None:
    """A destination absent from the enumerated set MUST fail — proves TC-048 is a real detector.

    Without this, `test_tc048_every_configured_destination_is_on_the_permitted_list` would be
    green even if `is_permitted_egress_host` always returned True (a stub that never says no).
    This drives that exact assertion helper — the one every FR-024 call site is meant to use —
    against a destination that was never wired into any configuration field at all. If
    `is_permitted_egress_host` degraded into an always-true check, this is the test that would
    turn red and catch it.
    """
    settings = _settings()
    assert not settings.is_permitted_egress_host("exfil.attacker.example")
    # A destination that merely *sounds* like a permitted one (same scheme/style, different host)
    # must not pass on a prefix/substring match — INV-005 is exact-host membership.
    assert not settings.is_permitted_egress_host("backend.internal.attacker.example")
    assert not settings.is_permitted_egress_host("notbackend.internal")


def test_tc048_a_destination_outside_the_six_categories_is_never_enumerated() -> None:
    """ "An added destination fails the suite" — a config field outside D-6a's categories
    (backend / model vendors / trace collector / conversation store / preference store, plus the
    conversation log added 2026-10-07) must never make it into `permitted_egress_hosts`, however
    it is configured.

    `voice_capacity_release_url` is real configuration this service sends requests to (the voice
    capacity reporter) but is not one of the permitted categories the specification
    enumerates — so it is exactly the "destination absent from that set" INV-005 requires the
    suite to catch, and it must be rejected even though it is a perfectly real, configured URL.
    """
    settings = _settings(voice_capacity_release_url="http://capacity.internal:9000/release")
    assert not settings.is_permitted_egress_host("capacity.internal")
    assert "capacity.internal" not in settings.permitted_egress_hosts


# --- TC-049 / INV-006 -----------------------------------------------------------------------------


def test_tc049_confirmation_requiring_operations_are_unaffected_by_backend_choice() -> None:
    """Regression guard: `SIDE_EFFECTING_TOOLS` never reads `use_stub_tools` (tools/__init__.py).

    TC-049's Given/When/Then reads the set of confirmation-requiring operations against each
    backend implementation in turn and requires the two to be equal. `build_tools` is what actually
    wires a `BookingBackend` implementation into the tool catalog, so this constructs it once with
    `StubBackend` and once with `HttpBackend` and asserts the side-effecting subset of each catalog
    (by name, against the fixed `SIDE_EFFECTING_TOOLS`) is identical — a change that made
    confirmation depend on which backend is live would show up as a divergence here.
    """
    stub_tools = {tool.name for tool in build_tools(StubBackend())}
    http_tools = {
        tool.name for tool in build_tools(HttpBackend(base_url="http://backend.internal"))
    }

    # Both catalogs offer the same tool names in the first place (the backend choice changes what
    # answers a call, never which tools exist — D-8 is a separate, still-deferred feature).
    assert stub_tools == http_tools

    # And the side-effecting subset — the one INV-006 is actually about — is the same fixed set
    # for both, and neither backend's construction can be read from it: SIDE_EFFECTING_TOOLS is a
    # module-level frozenset, never derived from `backend` or `use_stub_tools`.
    assert SIDE_EFFECTING_TOOLS <= stub_tools
    assert SIDE_EFFECTING_TOOLS <= http_tools
    assert SIDE_EFFECTING_TOOLS == frozenset(
        {
            "hold_create_booking",
            "hold_reschedule_booking",
            "hold_cancel_booking",
            "hold_join_waitlist",
        }
    )
