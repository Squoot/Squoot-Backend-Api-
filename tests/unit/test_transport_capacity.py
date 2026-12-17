"""Tests for #24 — report session end on every path, idempotent capacity release.

Covers FR-012, FR-014, INV-005 (TC-013, TC-015, TC-041) at the ``capacity.py`` module level: the
release call shape, idempotency keyed by session id, bounded state under sustained churn, and
graceful degradation when the report fails. ``test_transport_runner.py``/
``test_transport_resource_ownership.py`` cover the wiring into every ending path
(hangup/error/duration-cap/setup-failure/shutdown) through the real ``_run_voice_session``/
``_drain_sessions``/``lifespan``.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from concierge.transport.capacity import (
    _REPORTED_HISTORY_LIMIT,
    CapacityReporter,
    HeartbeatOutcome,
    HttpCapacityReporter,
    InMemoryReportFailureLog,
    NullCapacityReporter,
    SessionEndReport,
    idempotency_key_for,
)
from concierge.transport.session import TerminationReason


class RecordingFailureLog:
    def __init__(self) -> None:
        self.failures: list[tuple[str, BaseException]] = []

    def record_failure(self, session_id: str, error: BaseException) -> None:
        self.failures.append((session_id, error))


def _reporter(
    handler: Any,
    *,
    failure_log: InMemoryReportFailureLog | RecordingFailureLog | None = None,
    service_secret: str = "",
) -> tuple[HttpCapacityReporter, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def _record_and_handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(_record_and_handle), base_url="http://backend.test"
    )
    reporter = HttpCapacityReporter(
        "http://backend.test",
        client=client,
        failure_log=failure_log,
        service_secret=service_secret,
    )
    return reporter, requests


# --- NullCapacityReporter — the safe default while squoot_be doesn't exist -----------------


class TestNullCapacityReporter:
    async def test_reports_nothing_and_never_raises(self) -> None:
        reporter: CapacityReporter = NullCapacityReporter()

        await reporter.report_ended(
            SessionEndReport(session_id="s1", reason=TerminationReason.CLIENT_CLOSED)
        )  # must not raise


# --- FR-012 / TC-013: the API contract shape ------------------------------------------------


class TestHttpCapacityReporterCallShape:
    async def test_posts_to_the_documented_endpoint_with_the_idempotency_key(self) -> None:
        def _ok(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"ok": True})

        reporter, requests = _reporter(_ok)

        await reporter.report_ended(
            SessionEndReport(
                session_id="sess-abc", reason=TerminationReason.CLIENT_CLOSED, subject="user-1"
            )
        )

        assert len(requests) == 1
        request = requests[0]
        assert request.method == "POST"
        assert request.url.path == "/v1/voice/sessions/sess-abc/end"
        assert request.headers["idempotency-key"] == "sess-abc"

        import json as _json

        body = _json.loads(request.content)
        assert body["session_id"] == "sess-abc"
        assert body["reason"] == "client_closed"
        assert body["subject"] == "user-1"
        assert body["idempotency_key"] == "sess-abc"

    async def test_presents_the_service_secret_squoot_be_gates_the_endpoint_on(self) -> None:
        """squoot_be's ``ServiceAuth.Require`` (internal/voice/serviceauth.go) answers 401 to any
        release call without ``X-Voice-Service-Secret``, so a reporter that omits it never returns
        a single slot. With ``VOICE_MAX_PER_CALLER=1`` that refuses the caller's next call outright
        ("Voice is busy right now") until the lease lapses — the header IS the fix, not a detail.

        Deliberately NOT ``Authorization``: that header carries a user's bearer token everywhere
        else in this API, and the release call has no user.
        """

        def _ok(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(204)

        reporter, requests = _reporter(_ok, service_secret="s" * 32)

        await reporter.report_ended(
            SessionEndReport(session_id="sess-abc", reason=TerminationReason.CLIENT_CLOSED)
        )

        assert requests[0].headers["x-voice-service-secret"] == "s" * 32
        assert "authorization" not in requests[0].headers

    async def test_omits_the_service_secret_header_when_none_is_configured(self) -> None:
        """An unconfigured secret sends no header at all rather than an empty one — squoot_be
        rejects both, and an absent header keeps local runs against a no-auth stub working.
        """

        def _ok(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(204)

        reporter, requests = _reporter(_ok)

        await reporter.report_ended(
            SessionEndReport(session_id="sess-abc", reason=TerminationReason.CLIENT_CLOSED)
        )

        assert "x-voice-service-secret" not in requests[0].headers

    async def test_idempotency_key_is_the_bare_session_id(self) -> None:
        assert idempotency_key_for("pc-123") == "pc-123"

    async def test_subject_is_optional(self) -> None:
        def _ok(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"ok": True})

        reporter, requests = _reporter(_ok)

        await reporter.report_ended(
            SessionEndReport(session_id="sess-no-subject", reason=TerminationReason.SHUTDOWN)
        )

        import json as _json

        body = _json.loads(requests[0].content)
        assert body["subject"] is None


# --- FR-014 / TC-015: idempotent — release EXACTLY ONCE per session id ---------------------


class TestIdempotentRelease:
    async def test_reporting_the_same_session_twice_only_calls_the_backend_once(self) -> None:
        def _ok(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"ok": True})

        reporter, requests = _reporter(_ok)
        report = SessionEndReport(session_id="dup-session", reason=TerminationReason.ERROR)

        await reporter.report_ended(report)
        await reporter.report_ended(report)
        await reporter.report_ended(report)

        assert len(requests) == 1, (
            "a session reported ended more than once must release EXACTLY ONE unit of capacity "
            "— the fleet counter must never drift below true"
        )

    async def test_a_different_session_id_is_still_reported_independently(self) -> None:
        def _ok(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"ok": True})

        reporter, requests = _reporter(_ok)

        await reporter.report_ended(
            SessionEndReport(session_id="a", reason=TerminationReason.CLIENT_CLOSED)
        )
        await reporter.report_ended(
            SessionEndReport(session_id="b", reason=TerminationReason.CLIENT_CLOSED)
        )
        await reporter.report_ended(
            SessionEndReport(session_id="a", reason=TerminationReason.CLIENT_CLOSED)
        )

        assert len(requests) == 2
        assert {r.url.path for r in requests} == {
            "/v1/voice/sessions/a/end",
            "/v1/voice/sessions/b/end",
        }

    async def test_a_failed_report_is_not_marked_reported_and_a_retry_still_goes_out(self) -> None:
        """A report that never REACHED the backend (network failure) must not be treated as
        idempotently-satisfied — a later successful retry must still go out, or capacity is never
        released at all."""
        calls = {"n": 0}

        def _fail_once(_request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                raise httpx.ConnectError("connection refused")
            return httpx.Response(200, json={"ok": True})

        reporter, requests = _reporter(_fail_once)
        report = SessionEndReport(session_id="retry-me", reason=TerminationReason.ERROR)

        await reporter.report_ended(report)  # fails, swallowed
        await reporter.report_ended(report)  # must actually retry, not skip as "already reported"

        assert len(requests) == 2


# --- Bounded FIFO under sustained churn (the #18 trap, avoided here) -----------------------


class TestBoundedUnderChurn:
    async def test_reported_set_stays_bounded_under_thousands_of_distinct_sessions(self) -> None:
        def _ok(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"ok": True})

        reporter, requests = _reporter(_ok)

        for i in range(_REPORTED_HISTORY_LIMIT * 3):
            await reporter.report_ended(
                SessionEndReport(session_id=f"churn-{i}", reason=TerminationReason.CLIENT_CLOSED)
            )

        assert len(requests) == _REPORTED_HISTORY_LIMIT * 3, "every distinct session was reported"
        assert len(reporter._reported) <= _REPORTED_HISTORY_LIMIT  # noqa: SLF001

    async def test_a_recently_reported_session_is_still_deduped_after_heavy_churn(self) -> None:
        """Bounding the window must not break the guarantee it exists for — a session reported
        moments ago is still recognized as a duplicate."""

        def _ok(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"ok": True})

        reporter, requests = _reporter(_ok)

        for i in range(_REPORTED_HISTORY_LIMIT * 2):
            await reporter.report_ended(
                SessionEndReport(session_id=f"old-{i}", reason=TerminationReason.CLIENT_CLOSED)
            )

        recent = SessionEndReport(session_id="recent", reason=TerminationReason.DURATION_CAP)
        await reporter.report_ended(recent)
        count_after_first = len(requests)
        await reporter.report_ended(recent)

        assert len(requests) == count_after_first, "the just-reported session was reported again"


# --- Graceful degradation: a failure to report is recorded, never crashes, never raises -----


class TestReportFailureDegradesGracefully:
    async def test_a_network_failure_does_not_raise(self) -> None:
        def _boom(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        reporter, _requests = _reporter(_boom)

        await reporter.report_ended(
            SessionEndReport(session_id="s1", reason=TerminationReason.ERROR)
        )  # must not raise

    async def test_an_http_error_status_does_not_raise(self) -> None:
        def _server_error(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, json={"error": "boom"})

        reporter, _requests = _reporter(_server_error)

        await reporter.report_ended(
            SessionEndReport(session_id="s1", reason=TerminationReason.ERROR)
        )  # must not raise

    async def test_a_reporting_failure_is_recorded_not_silent(self) -> None:
        failure_log = RecordingFailureLog()

        def _boom(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        reporter, _requests = _reporter(_boom, failure_log=failure_log)

        await reporter.report_ended(
            SessionEndReport(session_id="failing-session", reason=TerminationReason.ERROR)
        )

        assert len(failure_log.failures) == 1
        session_id, error = failure_log.failures[0]
        assert session_id == "failing-session"
        assert isinstance(error, httpx.ConnectError)

    async def test_a_successful_report_records_no_failure(self) -> None:
        failure_log = RecordingFailureLog()

        def _ok(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"ok": True})

        reporter, _requests = _reporter(_ok, failure_log=failure_log)

        await reporter.report_ended(
            SessionEndReport(session_id="ok-session", reason=TerminationReason.CLIENT_CLOSED)
        )

        assert failure_log.failures == []

    def test_default_failure_log_is_an_in_memory_log_not_none(self) -> None:
        """A reporter built without an explicit failure_log must still record failures somewhere
        — never silently drop them because no sink was wired."""
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(200)),
        )
        reporter = HttpCapacityReporter("http://backend.test", client=client)

        assert isinstance(reporter._failure_log, InMemoryReportFailureLog)  # noqa: SLF001


class TestInMemoryReportFailureLogBounded:
    """The failure log itself must not become a second unbounded accumulator."""

    def test_failure_log_stays_bounded_under_heavy_churn(self) -> None:
        log = InMemoryReportFailureLog()

        for i in range(_REPORTED_HISTORY_LIMIT * 3):
            log.record_failure(f"s-{i}", RuntimeError("boom"))

        assert len(log.failed_session_ids) <= _REPORTED_HISTORY_LIMIT

    def test_a_recorded_failure_is_queryable(self) -> None:
        log = InMemoryReportFailureLog()
        error = RuntimeError("boom")

        log.record_failure("s1", error)

        assert log.error_for("s1") is error
        assert log.error_for("unknown") is None


# --- aclose mirrors BrainBridge's owned-client lifecycle ------------------------------------


class TestHttpCapacityReporterAclose:
    async def test_aclose_closes_the_owned_client(self) -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200)))
        reporter = HttpCapacityReporter("http://backend.test", client=client)

        await reporter.aclose()

        assert client.is_closed


class TestCapacityReporterProtocolConformance:
    def test_null_and_http_reporters_both_satisfy_the_protocol(self) -> None:
        null_reporter: CapacityReporter = NullCapacityReporter()
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200)))
        http_reporter: CapacityReporter = HttpCapacityReporter("http://backend.test", client=client)

        assert hasattr(null_reporter, "report_ended")
        assert hasattr(http_reporter, "report_ended")
        assert hasattr(null_reporter, "report_heartbeat")
        assert hasattr(http_reporter, "report_heartbeat")


# --- Lease heartbeat (2026-10-02): the always-on session renews its lease ----------------------


class TestLeaseHeartbeat:
    """squoot_be's contract: ``POST /v1/voice/sessions/{id}/heartbeat`` behind the same service auth
    as ``/end``, no body; 204 renewed, 404 lease gone (lapsed, released or never existed), 5xx
    anything else. The reporter folds each answer into a ``HeartbeatOutcome`` and never raises."""

    async def test_posts_the_heartbeat_with_service_auth_and_no_body(self) -> None:
        reporter, requests = _reporter(lambda _r: httpx.Response(204), service_secret="s" * 32)

        outcome = await reporter.report_heartbeat("sess-abc")

        assert outcome is HeartbeatOutcome.RENEWED
        assert len(requests) == 1
        request = requests[0]
        assert request.method == "POST"
        assert str(request.url) == "http://backend.test/v1/voice/sessions/sess-abc/heartbeat"
        assert request.headers["x-voice-service-secret"] == "s" * 32
        # A renewal, not a user action and not a release: no bearer, no idempotency key, no body.
        assert "authorization" not in request.headers
        assert "idempotency-key" not in request.headers
        assert request.content == b""

    async def test_omits_the_service_secret_header_when_none_is_configured(self) -> None:
        reporter, requests = _reporter(lambda _r: httpx.Response(204))

        await reporter.report_heartbeat("sess-abc")

        assert "x-voice-service-secret" not in requests[0].headers

    async def test_a_404_means_the_lease_is_gone(self) -> None:
        reporter, _ = _reporter(lambda _r: httpx.Response(404, json={"error": "not found"}))

        assert await reporter.report_heartbeat("sess-gone") is HeartbeatOutcome.LEASE_LOST

    @pytest.mark.parametrize("status", [401, 500, 502, 503])
    async def test_any_other_error_status_is_transient(self, status: int) -> None:
        """Only a 404 says anything about the lease. A 5xx (or a misconfigured secret's 401) must
        not end a live call — the next tick retries."""
        reporter, _ = _reporter(lambda _r: httpx.Response(status))

        assert await reporter.report_heartbeat("sess-abc") is HeartbeatOutcome.FAILED

    async def test_a_network_failure_is_transient_and_never_raises(self) -> None:
        def _boom(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        reporter, _ = _reporter(_boom)

        assert await reporter.report_heartbeat("sess-abc") is HeartbeatOutcome.FAILED

    async def test_heartbeats_are_never_deduplicated(self) -> None:
        """Unlike a release, every renewal must reach the backend — each one buys another TTL."""
        reporter, requests = _reporter(lambda _r: httpx.Response(204))

        await reporter.report_heartbeat("sess-abc")
        await reporter.report_heartbeat("sess-abc")

        assert len(requests) == 2

    async def test_the_null_reporter_has_no_lease_to_lose(self) -> None:
        assert await NullCapacityReporter().report_heartbeat("s1") is HeartbeatOutcome.RENEWED


@pytest.mark.parametrize(
    "reason",
    list(TerminationReason),
)
async def test_every_termination_reason_serializes_cleanly_in_the_report_payload(
    reason: TerminationReason,
) -> None:
    """FR-012 requires every ending path be reportable — every TerminationReason must round-trip
    through the payload without special-casing."""
    captured: list[httpx.Request] = []

    def _ok(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"ok": True})

    client = httpx.AsyncClient(transport=httpx.MockTransport(_ok), base_url="http://backend.test")
    reporter = HttpCapacityReporter("http://backend.test", client=client)

    await reporter.report_ended(SessionEndReport(session_id=f"s-{reason.value}", reason=reason))

    import json as _json

    body = _json.loads(captured[0].content)
    assert body["reason"] == reason.value


# --- FR-014 / TC-015: idempotent under CONCURRENCY, not just in sequence -------------------


def _latent_reporter(
    latency_seconds: float = 0.01,
) -> tuple[HttpCapacityReporter, list[httpx.Request]]:
    """A reporter whose backend actually suspends before answering.

    Every other fake in this module resolves its response synchronously, so a report is never
    in-flight across a suspension point and two reports can never overlap — which is exactly why
    the sequential idempotency tests above pass against an implementation that is not concurrency
    safe. Modelling latency is the whole point: it opens the window the real ending paths race in.
    """
    requests: list[httpx.Request] = []

    async def _slow_ok(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        await asyncio.sleep(latency_seconds)
        return httpx.Response(200, json={"ok": True})

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(_slow_ok), base_url="http://backend.test"
    )
    return HttpCapacityReporter("http://backend.test", client=client), requests


class TestIdempotentReleaseUnderConcurrency:
    """The drain-vs-teardown race ``runner.py`` documents at both of its ``report_ended`` call
    sites: ``_drain_sessions`` force-ends a session at shutdown while that session's own
    ``_run_voice_session`` ``finally`` is reporting the same end. Both call sites are written on
    the stated assumption that the second report is "a cheap, safe no-op rather than a second
    release" — these tests hold this module to that promise.
    """

    async def test_two_concurrent_reports_for_one_session_release_capacity_exactly_once(
        self,
    ) -> None:
        reporter, requests = _latent_reporter()
        report = SessionEndReport(session_id="race-me", reason=TerminationReason.ERROR)

        await asyncio.gather(reporter.report_ended(report), reporter.report_ended(report))

        assert len(requests) == 1, (
            "two ending paths reporting the same session concurrently released capacity twice — "
            "squoot_be's fleet counter drifts BELOW true and a slot vanishes permanently (FR-014)"
        )

    async def test_many_concurrent_reports_for_one_session_still_release_exactly_once(self) -> None:
        reporter, requests = _latent_reporter()
        report = SessionEndReport(session_id="thundering-herd", reason=TerminationReason.SHUTDOWN)

        await asyncio.gather(*(reporter.report_ended(report) for _ in range(25)))

        assert len(requests) == 1

    async def test_distinct_sessions_are_reported_concurrently_not_serialized(self) -> None:
        """Guarding the race must not serialize the drain: a shutdown reports every live session,
        and one slow backend call must not queue all the others behind it (FR-026's bounded wait).
        """
        latency = 0.02
        reporter, requests = _latent_reporter(latency)

        started = asyncio.get_running_loop().time()
        await asyncio.gather(
            *(
                reporter.report_ended(
                    SessionEndReport(session_id=f"s{i}", reason=TerminationReason.SHUTDOWN)
                )
                for i in range(20)
            )
        )
        elapsed = asyncio.get_running_loop().time() - started

        assert len(requests) == 20, "every distinct session must still be released"
        assert elapsed < latency * 20 / 2, (
            f"releases for distinct sessions serialized ({elapsed:.3f}s for 20 x {latency}s) — "
            "a per-session guard must not become a global one"
        )

    async def test_a_concurrent_report_that_fails_still_permits_a_later_retry(self) -> None:
        """The failure path must keep its existing meaning under concurrency: a report that never
        reached the backend is not idempotently satisfied, so capacity is not stranded.
        """
        calls = {"n": 0}

        async def _fail_then_ok(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            await asyncio.sleep(0.01)
            if calls["n"] == 1:
                raise httpx.ConnectError("connection refused")
            return httpx.Response(200, json={"ok": True})

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(_fail_then_ok), base_url="http://backend.test"
        )
        reporter = HttpCapacityReporter("http://backend.test", client=client)
        report = SessionEndReport(session_id="retry-under-race", reason=TerminationReason.ERROR)

        await reporter.report_ended(report)  # fails, swallowed, NOT marked reported
        await reporter.report_ended(report)  # must retry
        await reporter.report_ended(report)  # now genuinely a duplicate

        assert calls["n"] == 2

    async def test_in_flight_lock_bookkeeping_leaves_nothing_behind(self) -> None:
        """The per-session locks are the kind of structure #18 leaked: keyed by session id and
        added to on every report. Nothing may accumulate once the reports are done.
        """
        reporter, _requests = _latent_reporter(0.0)

        for i in range(_REPORTED_HISTORY_LIMIT * 2):
            report = SessionEndReport(
                session_id=f"lock-{i}", reason=TerminationReason.CLIENT_CLOSED
            )
            await asyncio.gather(reporter.report_ended(report), reporter.report_ended(report))

        assert reporter._locks == {}, "per-session locks outlived their reports"  # noqa: SLF001
        assert reporter._lock_waiters == {}, "waiter counts outlived their reports"  # noqa: SLF001
