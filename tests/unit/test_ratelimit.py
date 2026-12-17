"""Rate limiting on the turn endpoint, and admission control on voice sessions (F1).

Neither FastAPI app had any middleware at all. On a service whose main cost centre is a frontier
model, that is a cost-DoS: one authenticated caller could drive unbounded Bedrock spend, and the
concierge had none of the protection the Go backend's ``ratelimit`` package gives the monolith.

Two mechanisms with deliberately different keys, and the difference is the point:

* ``/v1/chat`` limits **per principal**. Identity is verified and available there, and it is the
  only key that cannot be cycled by the client.
* ``/webrtc/offer`` bounds **concurrent sessions, identity-free**. The voice transport is forbidden
  from deciding anything on the basis of who is calling (INV-001/INV-014) — ``_opaque_subject``'s
  docstring is explicit that nothing may be "granted, denied, or scoped" on it — so admission
  control there bounds this process's resources instead. Per-user voice fairness needs authoritative
  identity and belongs at squoot_be (ADR-0013).
"""

from __future__ import annotations

import base64
import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.api import create_app
from concierge.api.ratelimit import TokenBucketLimiter
from concierge.brain.graph import build_graph
from concierge.config import get_settings
from concierge.tools.backend import StubBackend
from concierge.transport.session import (
    TerminationReason,
    VoiceAtCapacityError,
    VoiceSessionRegistry,
)


class _Clock:
    """A hand-cranked clock: no test here ever sleeps."""

    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


# --- The bucket ----------------------------------------------------------------------------


def test_a_burst_is_allowed_then_the_next_call_is_refused() -> None:
    limiter = TokenBucketLimiter(rate_per_minute=60, burst=3, clock=_Clock())

    assert [limiter.check("u1").allowed for _ in range(4)] == [True, True, True, False]


def test_allowance_returns_as_time_passes() -> None:
    clock = _Clock()
    limiter = TokenBucketLimiter(rate_per_minute=60, burst=2, clock=clock)
    limiter.check("u1")
    limiter.check("u1")
    assert limiter.check("u1").allowed is False

    clock.now = 1.0  # 60/min = one token per second

    assert limiter.check("u1").allowed is True


def test_one_caller_cannot_spend_another_callers_allowance() -> None:
    """The whole point of keying on identity — otherwise it is a global outage switch."""
    limiter = TokenBucketLimiter(rate_per_minute=60, burst=2, clock=_Clock())
    limiter.check("noisy")
    limiter.check("noisy")
    assert limiter.check("noisy").allowed is False

    assert limiter.check("quiet").allowed is True


def test_a_refused_call_does_not_consume_allowance() -> None:
    """A client that ignores 429s must not be able to hold its own bucket empty forever.

    If a rejected call still charged a token, a hot retry loop would out-pace the refill and the
    caller could never recover — the limiter would convert a misbehaving client into a permanently
    broken one.
    """
    clock = _Clock()
    limiter = TokenBucketLimiter(rate_per_minute=60, burst=1, clock=clock)
    limiter.check("u1")

    for _ in range(50):  # hammering while refused
        assert limiter.check("u1").allowed is False

    clock.now = 1.0
    assert limiter.check("u1").allowed is True


def test_a_refusal_reports_how_long_to_wait() -> None:
    limiter = TokenBucketLimiter(rate_per_minute=60, burst=1, clock=_Clock())
    limiter.check("u1")

    decision = limiter.check("u1")

    assert decision.allowed is False
    assert decision.retry_after_seconds == pytest.approx(1.0)


def test_a_first_time_caller_starts_with_a_full_bucket() -> None:
    """The burst is an allowance, not something a caller has to idle to earn."""
    limiter = TokenBucketLimiter(rate_per_minute=1, burst=5, clock=_Clock())

    assert all(limiter.check("brand-new").allowed for _ in range(5))


def test_a_rate_of_zero_disables_the_limiter() -> None:
    limiter = TokenBucketLimiter(rate_per_minute=0, burst=1, clock=_Clock())

    assert all(limiter.check("u1").allowed for _ in range(100))


def test_a_burst_of_zero_is_rejected_rather_than_refusing_every_request() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        TokenBucketLimiter(rate_per_minute=60, burst=0)


# --- Over HTTP -----------------------------------------------------------------------------


def _jwt(sub: str) -> str:
    def b64(d: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': sub})}.sig"


class _AlwaysReplies:
    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        return AIMessage(content="hi")


def _client(monkeypatch, *, rate: str = "60", burst: str = "2") -> TestClient:
    monkeypatch.setenv("CONCIERGE_CHAT_RATE_LIMIT_PER_MINUTE", rate)
    monkeypatch.setenv("CONCIERGE_CHAT_RATE_LIMIT_BURST", burst)
    get_settings.cache_clear()
    graph = build_graph(
        StubBackend(),
        checkpointer=InMemorySaver(),
        model_factory=lambda tier, tools: _AlwaysReplies(),
    )
    return TestClient(create_app(graph=graph))


def _turn(client: TestClient, sub: str = "u1"):
    return client.post(
        "/v1/chat",
        headers={"Authorization": f"Bearer {_jwt(sub)}"},
        json={"session_id": "s1", "message": "hi"},
    )


def test_exceeding_the_allowance_is_a_429_with_retry_after(monkeypatch) -> None:
    client = _client(monkeypatch, burst="2")

    assert _turn(client).status_code == 200
    assert _turn(client).status_code == 200
    refused = _turn(client)

    assert refused.status_code == 429
    assert int(refused.headers["Retry-After"]) >= 1


def test_two_users_do_not_share_an_allowance_over_http(monkeypatch) -> None:
    client = _client(monkeypatch, burst="1")
    assert _turn(client, "user-a").status_code == 200
    assert _turn(client, "user-a").status_code == 429

    assert _turn(client, "user-b").status_code == 200


def test_an_unauthenticated_request_never_consumes_an_allowance(monkeypatch) -> None:
    """The 401 comes first, so an attacker with no credential cannot drain a real user's bucket."""
    client = _client(monkeypatch, burst="1")

    for _ in range(10):
        assert (
            client.post("/v1/chat", json={"session_id": "s1", "message": "hi"}).status_code == 401
        )

    assert _turn(client, "u1").status_code == 200


def test_disabling_the_limit_leaves_the_endpoint_unthrottled(monkeypatch) -> None:
    client = _client(monkeypatch, rate="0")

    assert all(_turn(client).status_code == 200 for _ in range(20))


def test_two_apps_in_one_process_do_not_share_buckets(monkeypatch) -> None:
    """The limiter lives on ``app.state``, not in a module singleton.

    A cached singleton would make every app built in a process share one bucket — which is both
    wrong (a second deployment target would inherit the first's traffic) and the reason a suite of
    independent tests would start 429-ing each other.
    """
    first = _client(monkeypatch, burst="1")
    assert _turn(first).status_code == 200
    assert _turn(first).status_code == 429

    second = _client(monkeypatch, burst="1")
    assert _turn(second).status_code == 200


# --- Voice admission control ---------------------------------------------------------------


def _registry(limit: int) -> VoiceSessionRegistry:
    return VoiceSessionRegistry(
        voice_enabled=True,
        max_session_seconds=900,
        clock=_Clock(),
        max_concurrent_sessions=limit,
    )


def test_a_full_process_refuses_another_voice_session() -> None:
    registry = _registry(2)
    registry.start_session("s1")
    registry.start_session("s2")

    assert registry.has_capacity() is False
    with pytest.raises(VoiceAtCapacityError):
        registry.start_session("s3")


def test_ending_a_session_frees_capacity() -> None:
    """Capacity must track live sessions, not sessions ever started."""
    registry = _registry(1)
    registry.start_session("s1")
    registry.end_session("s1", TerminationReason.CLIENT_CLOSED)

    assert registry.has_capacity() is True
    registry.start_session("s2")  # must not raise


def test_a_limit_of_zero_means_unlimited() -> None:
    registry = _registry(0)

    for i in range(50):
        registry.start_session(f"s{i}")

    assert registry.has_capacity() is True


def test_a_full_process_sheds_the_offer_before_the_sdp_exchange(monkeypatch) -> None:
    """503 at the offer, not after negotiating a connection that then gets torn down.

    Shedding early is what makes the cap useful to a load balancer: a cheap refusal it can retry
    against another task, rather than an accepted session this one cannot service.
    """
    from concierge.transport import runner as runner_module

    class _FakeHandler:
        def __init__(self) -> None:
            self.calls = 0

        async def handle_web_request(self, _request: Any, callback: Any) -> dict[str, str]:
            self.calls += 1
            return {"sdp": "v=0", "type": "answer", "pc_id": "pc-test"}

    monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
    monkeypatch.setenv("CONCIERGE_VOICE_MAX_CONCURRENT_SESSIONS", "1")
    runner_module.get_settings.cache_clear()

    # The offer is verified before capacity is decided (a restart for a live call is exempt from
    # the cap, so the body must be read first), so this first offer carries a real artifact.
    from ._helpers import mint_test_artifact, permission_verifier_for_tests

    app = runner_module.create_app(
        lifespan_=None, permission_verifier=permission_verifier_for_tests()
    )
    handler = _FakeHandler()
    app.state.webrtc_handler = handler
    app.state.voice_sessions.start_session("already-running")
    client = TestClient(app)

    response = client.post(
        "/webrtc/offer",
        json={"sdp": "v=0", "type": "offer"},
        headers={"X-Voice-Permission": mint_test_artifact()},
    )

    assert response.status_code == 503
    assert handler.calls == 0, "the SDP exchange ran even though the process was full"


def test_capacity_is_not_keyed_on_identity() -> None:
    """INV-001/INV-014: the transport bounds resources, it does not decide who may call.

    ``start_session`` took only a session id, so that adding identity had to be a deliberate act
    with a failing test attached. It now takes the caller's opaque ``subject`` (2026-10-06, newest
    line wins) — only so a caller's newer session can end their older one on this task, which
    ``squoot_be`` already decided when it evicted the older lease. Admission must stay blind to it:
    who is calling changes neither whether a session is admitted nor what it counts against.
    """
    import inspect

    registry = VoiceSessionRegistry(
        voice_enabled=True, max_session_seconds=None, max_concurrent_sessions=1, clock=lambda: 0.0
    )
    registry.start_session("first", subject="caller-1")

    assert not registry.has_capacity()
    for subject in ("caller-1", "caller-2", None):
        with pytest.raises(VoiceAtCapacityError):
            registry.start_session("next", subject=subject)
    params = set(inspect.signature(VoiceSessionRegistry.start_session).parameters) - {"self"}
    assert params == {"session_id", "subject"}
