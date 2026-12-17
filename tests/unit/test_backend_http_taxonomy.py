"""T-2a/T-2b: the backend failure taxonomy — refusal, unreachable, unparseable,
unrecognised-field, timeout and empty are outcomes that must never collapse into each other.

Criteria proved here, verbatim by id:

- **FR-011** — distinguish a backend authorization refusal from an empty result (TC-017)
- **FR-012** — distinguish an unreachable backend from an empty result (TC-018)
- **FR-013** — bound every backend request with a configurable timeout whose default is at most
  half the voice turn budget (TC-019)
- **FR-014** — report a backend response it cannot parse as a failed tool call (TC-020)
- **FR-015** — ignore fields it does not recognise in an otherwise valid backend response (TC-021)
- edge — a caller authorized for nothing gets empty reads, not failures (TC-059)
- edge — a server error, a not-found and a timeout are three distinguishable outcomes (TC-055)

**TC-019 is driven through the REAL ``HttpxTransport``** (an ``httpx.MockTransport``-backed
session whose handler sleeps past the bound), for the same reason T-2a's TC-018 is: a fake
transport that simply raises after being awaited proves nothing about whether the configured
number ever reaches the actual request. ``HttpBackend.__init__`` accepting a ``timeout`` kwarg and
``_build_backend`` passing ``settings.backend_timeout_seconds`` to it (verified at
``src/concierge/api/__init__.py:163-166``) is necessary but not sufficient — the bound must also
be the value handed to ``self._transport.request(..., timeout=self._timeout)``
(``backend_http.py:315``) on every call, which is what actually stops httpx from waiting forever.

Most of this taxonomy is already correct in ``HttpBackend._get``
(``src/concierge/tools/backend_http.py:285-341``) and ``_parse_booking`` (``:203-241``) — T-1 built
it. What is NOT yet correct: the timeout branch. ``httpx.TimeoutException`` does not subclass the
builtin ``TimeoutError``, so the ``except TimeoutError`` branch at ``backend_http.py:307`` never
fires for the real ``HttpxTransport`` and every production timeout falls into ``except Exception``
below it, recorded as ``unreachable`` rather than ``timeout``. TC-018 below is driven through the
REAL ``HttpxTransport`` (an ``httpx.MockTransport``-backed session, not the fake transport class) —
a fake transport that simply raises ``ConnectionError`` would pass whether or not this defect is
fixed, which is exactly the trap ``verify-the-injection-not-just-the-test`` warns about.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from typing import Any

import httpx
import pytest

from concierge.tools.backend import BackendError
from concierge.tools.backend_http import HttpBackend, HttpxTransport
from concierge.tools.principal import Principal

CALLER = Principal(user_id="usr_taxonomy_1", access_token="inbound-token-taxonomy-1")

# The real nested row (see the tracer fixture for the provenance); location_id/timezone are the
# top-level fields the backend change in flight adds.
PINNED_ROW: dict[str, Any] = {
    "id": "appt-uuid-9001",
    "booking_ref": "SQ_9001",
    "status": 2,
    "start_at": "2026-09-20T02:00:00Z",
    "end_at": "2026-09-20T02:30:00Z",
    "business": {"id": "biz_tester_salon", "name": "Tester Salon"},
    "services": [
        {
            "service_id": "svc-1",
            "name": "Men's Haircut",
            "staff": {"id": "staff-1", "name": "Geoffrey"},
        }
    ],
    "location_id": "loc_tester_1",
    "timezone": "Australia/Sydney",
}


class FakeBackendTransport:
    """Same shape as T-1's fixture (``tests/unit/test_backend_http_tracer.py``), duplicated here
    rather than imported: that module is locked and this file must not depend on its internals
    changing out from under it."""

    def __init__(
        self,
        *,
        status_code: int = 200,
        body: Any = None,
        raises: Exception | None = None,
    ) -> None:
        self.status_code = status_code
        self.body = [] if body is None else body
        self.raises = raises
        self.requests: list[dict[str, Any]] = []

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,  # noqa: ASYNC109
    ) -> tuple[int, bytes]:
        self.requests.append(
            {"method": method, "url": url, "headers": dict(headers or {}), "timeout": timeout}
        )
        if self.raises is not None:
            raise self.raises
        return self.status_code, json.dumps(self.body).encode()


class RecordingSink:
    def __init__(self) -> None:
        self.records: list[Any] = []

    def record(self, entry: Any) -> None:
        self.records.append(entry)


def _http_backend(transport: Any, recorder: Any = None, **kwargs: Any) -> HttpBackend:
    return HttpBackend(
        base_url="http://squoot-be.squoot.local:8080",
        transport=transport,
        recorder=recorder,
        **kwargs,
    )


# =============================================================================================
# TC-017 / FR-011 — a refusal is distinguishable from an empty result
# =============================================================================================


async def test_tc017_refusal_is_distinguishable_from_empty_result() -> None:
    """TC-017 (FR-011): given a backend refusing a request as unauthorized, when the tool runs,
    then the outcome is a refusal distinguishable from an empty result."""
    sink = RecordingSink()
    refused = _http_backend(
        FakeBackendTransport(status_code=401, body={"error": "unauthorized"}), recorder=sink
    )
    with pytest.raises(BackendError):
        await refused.my_bookings(CALLER)
    refusal_outcome = sink.records[0].outcome

    empty_sink = RecordingSink()
    empty = _http_backend(FakeBackendTransport(body=[]), recorder=empty_sink)
    result = await empty.my_bookings(CALLER)

    assert result == [], "an authorized-but-empty read must not raise"
    empty_outcome = empty_sink.records[0].outcome
    assert refusal_outcome != empty_outcome, (
        "a refusal and an empty result must never share an outcome"
    )
    assert refusal_outcome == "refused"
    assert empty_outcome == "ok"


async def test_tc017_a_403_refusal_is_recorded_the_same_way_as_a_401() -> None:
    """TC-017 (FR-011): the refusal outcome must not be an artifact of one specific status code."""
    sink = RecordingSink()
    backend = _http_backend(FakeBackendTransport(status_code=403), recorder=sink)
    with pytest.raises(BackendError):
        await backend.my_bookings(CALLER)
    assert sink.records[0].outcome == "refused"


# =============================================================================================
# TC-018 / FR-012 — an unreachable backend is distinguishable from an empty result
#
# Driven through the REAL HttpxTransport, not the fake: this is the transport the fix targets.
# =============================================================================================


def _mock_transport_backend(handler: Any, recorder: Any = None) -> HttpBackend:
    """A backend wired to the REAL ``HttpxTransport``, with the socket itself replaced by
    ``httpx.MockTransport``. This constructs a genuine ``httpx.AsyncClient`` and drives a genuine
    request through it, so whatever exception type httpx actually raises is what this test sees —
    a fake transport class could not exhibit the defect this task fixes."""
    session = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    transport = HttpxTransport(session_factory=lambda: session)
    return HttpBackend(
        base_url="http://squoot-be.squoot.local:8080",
        transport=transport,
        recorder=recorder,
    )


async def test_tc018_a_connect_timeout_through_the_real_transport_is_an_unreachable_outcome() -> (
    None
):
    """TC-018 (FR-012), through the real ``HttpxTransport``: a connect timeout must be recorded
    as an inability to answer, distinguishable from an empty result — not silently swallowed."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("connect timed out", request=request)

    sink = RecordingSink()
    backend = _mock_transport_backend(handler, recorder=sink)

    with pytest.raises(BackendError):
        await backend.my_bookings(CALLER)

    assert len(sink.records) == 1
    outcome = sink.records[0].outcome
    assert outcome != "ok", "a timeout must never be recorded as a success"
    assert outcome in ("timeout", "unreachable"), (
        f"a connect timeout must record a failure outcome naming an inability to answer, got "
        f"{outcome!r}"
    )


async def test_tc018_a_read_timeout_through_the_real_transport_is_recorded_as_a_timeout() -> None:
    """TC-018 (FR-012): the confirmed defect. ``httpx.ReadTimeout`` (a subclass of
    ``httpx.TimeoutException``) does not subclass the builtin ``TimeoutError``, so it must be
    caught on its own terms — not fall through to the generic ``unreachable`` branch, which would
    make a slow backend indistinguishable from a down one."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out", request=request)

    sink = RecordingSink()
    backend = _mock_transport_backend(handler, recorder=sink)

    with pytest.raises(BackendError):
        await backend.my_bookings(CALLER)

    assert len(sink.records) == 1
    assert sink.records[0].outcome == "timeout", (
        "a real httpx timeout must be recorded as 'timeout', not folded into 'unreachable' — "
        "httpx.TimeoutException does not subclass the builtin TimeoutError"
    )


async def test_tc018_a_connection_error_through_the_real_transport_is_unreachable() -> None:
    """TC-018 (FR-012): a genuine connection failure (not a timeout) through the real transport
    must still be recorded as unreachable, and distinguishable from the timeout outcome above."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    sink = RecordingSink()
    backend = _mock_transport_backend(handler, recorder=sink)

    with pytest.raises(BackendError):
        await backend.my_bookings(CALLER)

    assert sink.records[0].outcome == "unreachable"


async def test_tc018_unreachable_is_distinguishable_from_empty_result() -> None:
    """TC-018 (FR-012): given an unreachable backend, when a tool runs, then the outcome is an
    inability to answer distinguishable from an empty result."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    sink = RecordingSink()
    unreachable = _mock_transport_backend(handler, recorder=sink)
    with pytest.raises(BackendError):
        await unreachable.my_bookings(CALLER)

    empty_sink = RecordingSink()
    empty = _http_backend(FakeBackendTransport(body=[]), recorder=empty_sink)
    result = await empty.my_bookings(CALLER)

    assert result == []
    assert sink.records[0].outcome != empty_sink.records[0].outcome


# =============================================================================================
# TC-020 / FR-014 — an unparseable body fails the tool call rather than returning partial data
# =============================================================================================


class InvalidJsonTransport:
    """Returns bytes that are not valid JSON at all — the fixture's ``FakeBackendTransport``
    always round-trips through ``json.dumps``, which cannot produce this shape."""

    def __init__(self) -> None:
        self.requests: list[Any] = []

    async def request(self, method: str, url: str, **kwargs: Any) -> tuple[int, bytes]:
        self.requests.append({"method": method, "url": url})
        return 200, b"{not valid json"


async def test_tc020_a_body_that_is_not_json_fails_the_call() -> None:
    """TC-020 (FR-014): given a backend returning a body that cannot be parsed, when a tool runs,
    then the tool call fails rather than returning partial data."""
    sink = RecordingSink()
    backend = _http_backend(InvalidJsonTransport(), recorder=sink)
    with pytest.raises(BackendError):
        await backend.my_bookings(CALLER)


async def test_tc020_a_json_body_that_is_not_a_list_fails_the_call() -> None:
    """TC-020 (FR-014): the body parses as JSON but is the wrong shape (an object instead of the
    expected list of rows) — still a parse failure, not a partial answer."""
    backend = _http_backend(FakeBackendTransport(body={"not": "a list"}))
    with pytest.raises(BackendError):
        await backend.my_bookings(CALLER)


async def test_tc020_a_row_missing_a_required_field_fails_the_call() -> None:
    """TC-020 (FR-014): one malformed row must fail the whole call, not be dropped silently to
    leave a partially populated answer."""
    good_row = dict(PINNED_ROW)
    bad_row = dict(PINNED_ROW)
    del bad_row["booking_ref"]
    backend = _http_backend(FakeBackendTransport(body=[good_row, bad_row]))
    with pytest.raises(BackendError):
        await backend.my_bookings(CALLER)


# =============================================================================================
# TC-021 / FR-015 — an unrecognised field in an otherwise valid response is ignored
# =============================================================================================


async def test_tc021_an_unrecognised_field_is_ignored_and_the_call_succeeds() -> None:
    """TC-021 (FR-015): given a valid backend response carrying an unrecognised field, when it is
    parsed, then the known fields are used and the call succeeds."""
    row_with_extra_field = dict(PINNED_ROW)
    row_with_extra_field["some_future_field_this_client_has_never_heard_of"] = {"nested": True}
    backend = _http_backend(FakeBackendTransport(body=[row_with_extra_field]))

    bookings = await backend.my_bookings(CALLER)

    assert len(bookings) == 1
    assert bookings[0].booking_ref == "SQ_9001"
    assert bookings[0].service == "Men's Haircut"


async def test_tc021_several_unrecognised_fields_at_once_are_all_ignored() -> None:
    """TC-021 (FR-015): the guard must hold for more than one unrecognised field simultaneously,
    or "ignore unrecognised fields" degrades to "ignore the first one"."""
    row = dict(PINNED_ROW)
    row["unexpected_a"] = 1
    row["unexpected_b"] = "x"
    row["unexpected_c"] = None
    backend = _http_backend(FakeBackendTransport(body=[row]))

    bookings = await backend.my_bookings(CALLER)

    assert len(bookings) == 1
    assert bookings[0].booking_ref == "SQ_9001"


# =============================================================================================
# TC-059 / edge — a caller authorized for nothing gets empty reads, not failures
# =============================================================================================


async def test_tc059_a_caller_with_nothing_to_read_gets_an_empty_result_not_a_failure() -> None:
    """TC-059 (edge): given a caller authorized for nothing, when every read runs, then each
    returns empty rather than failing — an empty answer must never be manufactured as, or
    confused with, any failure outcome above."""
    sink = RecordingSink()
    backend = _http_backend(FakeBackendTransport(status_code=200, body=[]), recorder=sink)

    result = await backend.my_bookings(CALLER)

    assert result == []
    assert sink.records[0].outcome == "ok"
    assert not sink.records[0].reason, (
        "an empty-but-authorized read must not carry a failure reason"
    )


# =============================================================================================
# TC-019 / FR-013 — every request is bound by a configurable timeout, default at most half the
# voice turn budget
#
# Driven through the REAL HttpxTransport: a handler that sleeps past the bound proves httpx was
# actually told to stop waiting, not merely that a number was threaded through constructors.
# =============================================================================================


class _NeverRespondingServer:
    """A real TCP listener that accepts the connection and then sends nothing back, ever.

    ``httpx.MockTransport`` was tried first and rejected: it calls its handler directly with no
    connection pool or socket underneath, so a handler that merely ``await``s past the configured
    timeout is never actually raced against httpx's read-timeout machinery — the call returns
    whenever the handler chooses to, regardless of what ``timeout=`` was. Only a genuine socket
    that withholds bytes exercises the real code path this criterion is about.
    """

    def __init__(self) -> None:
        self._server: asyncio.AbstractServer | None = None
        self.port: int = 0
        self._connection_tasks: list[asyncio.Task[None]] = []

    async def __aenter__(self) -> _NeverRespondingServer:
        async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            # Read the request so the client's write completes, then hold the connection open
            # and never write a response — this is what a hung backend looks like on the wire.
            try:
                await reader.read(65536)
                await asyncio.sleep(3600)
            except (ConnectionError, asyncio.CancelledError):
                pass
            finally:
                writer.close()

        async def _handle_tracked(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            # asyncio.Server.wait_closed() (3.12) blocks until every open connection's handler
            # task finishes on its own — it does NOT cancel them. A handler that sleeps for an
            # hour would otherwise wedge every test after this one forever, so each connection's
            # task is tracked here and force-cancelled in __aexit__ instead of waited out.
            self._connection_tasks.append(asyncio.current_task())  # type: ignore[arg-type]
            await _handle(reader, writer)

        self._server = await asyncio.start_server(_handle_tracked, host="127.0.0.1", port=0)
        self.port = self._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        assert self._server is not None
        self._server.close()
        for task in self._connection_tasks:
            task.cancel()
        for task in self._connection_tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await self._server.wait_closed()


def _real_socket_backend(
    port: int, *, timeout: float | None = None, recorder: Any = None
) -> HttpBackend:
    """A backend over the REAL ``HttpxTransport`` with no transport substitution at all — a
    genuine ``httpx.AsyncClient`` making a genuine TCP connection to ``_NeverRespondingServer``."""
    kwargs: dict[str, Any] = {}
    if timeout is not None:
        kwargs["timeout"] = timeout
    return HttpBackend(
        base_url=f"http://127.0.0.1:{port}",
        transport=HttpxTransport(),
        recorder=recorder,
        **kwargs,
    )


async def test_tc019_a_backend_that_never_responds_ends_within_the_default_bound() -> None:
    """TC-019 (FR-013): given a backend that never responds, when a tool runs, then the call ends
    within the configured (default) bound rather than hanging — and that default is at most half
    the voice turn budget (`voice_preload.py:76`'s 5.0s), verified directly here rather than
    merely trusted from the docstring citation."""
    from concierge.tools.backend_http import DEFAULT_TIMEOUT_SECONDS

    assert DEFAULT_TIMEOUT_SECONDS <= 5.0 / 2, (
        "the default backend timeout must be at most half the voice turn budget"
    )

    async with _NeverRespondingServer() as server:
        sink = RecordingSink()
        backend = _real_socket_backend(server.port, recorder=sink)

        started = time.monotonic()
        with pytest.raises(BackendError):
            await backend.my_bookings(CALLER)
        elapsed = time.monotonic() - started

    # Generous slack for CI/scheduler jitter, but nowhere near the 3600s the server would hold
    # the connection open for if the bound were not actually applied to the request.
    assert elapsed < DEFAULT_TIMEOUT_SECONDS + 5, (
        f"the call took {elapsed:.2f}s — the configured timeout was not applied to the request"
    )
    assert sink.records[0].outcome == "timeout"


async def test_tc019_a_configured_non_default_timeout_is_honoured_not_silently_replaced() -> None:
    """TC-019 (FR-013): a non-default configured value must reach the actual request, not be
    silently replaced by ``DEFAULT_TIMEOUT_SECONDS``. Configures a bound far below the default and
    proves the call ends near THAT bound, not near the default — the failure this criterion exists
    to catch (a configured value that reaches the client but never reaches the request) would look
    identical to the default-only test above unless the configured value actually shortens the
    wait."""
    configured_timeout = 0.3
    from concierge.tools.backend_http import DEFAULT_TIMEOUT_SECONDS

    assert configured_timeout < DEFAULT_TIMEOUT_SECONDS, (
        "the configured value in this test must differ from the default to prove it is honoured"
    )

    async with _NeverRespondingServer() as server:
        sink = RecordingSink()
        backend = _real_socket_backend(server.port, timeout=configured_timeout, recorder=sink)

        started = time.monotonic()
        with pytest.raises(BackendError):
            await backend.my_bookings(CALLER)
        elapsed = time.monotonic() - started

    assert elapsed < DEFAULT_TIMEOUT_SECONDS, (
        f"the call took {elapsed:.2f}s, at least as long as the {DEFAULT_TIMEOUT_SECONDS}s "
        "default — the configured (shorter) timeout was not honoured; it was silently replaced"
    )
    assert sink.records[0].outcome == "timeout"


# =============================================================================================
# TC-055 / edge — a server error, a not-found and a timeout are three distinguishable outcomes
# =============================================================================================


async def test_tc055_server_error_not_found_and_timeout_are_three_distinct_outcomes() -> None:
    """TC-055 (edge): given a backend returning a server error, a not-found and a timeout in
    turn, when each is handled, then the three are all distinguishable from an empty/successful
    result and the timeout is distinguishable from either HTTP error status.

    A 500 and a 404 both land on the single ``"error"`` outcome by design (FR-011/FR-012/FR-014
    name refusal, unreachable/timeout, and unparseable as the outcomes that must stay separate;
    no FR asks the client to distinguish HTTP status codes from each other within the >=400,
    non-refusal range) — so this does not assert 500 and 404 differ from each other, only that
    neither is confusable with a timeout or a success.
    """
    server_error_sink = RecordingSink()
    server_error_backend = _http_backend(
        FakeBackendTransport(status_code=500), recorder=server_error_sink
    )
    with pytest.raises(BackendError):
        await server_error_backend.my_bookings(CALLER)

    not_found_sink = RecordingSink()
    not_found_backend = _http_backend(
        FakeBackendTransport(status_code=404), recorder=not_found_sink
    )
    with pytest.raises(BackendError):
        await not_found_backend.my_bookings(CALLER)

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out", request=request)

    timeout_sink = RecordingSink()
    timeout_backend = _mock_transport_backend(timeout_handler, recorder=timeout_sink)
    with pytest.raises(BackendError):
        await timeout_backend.my_bookings(CALLER)

    server_error_outcome = server_error_sink.records[0].outcome
    not_found_outcome = not_found_sink.records[0].outcome
    timeout_outcome = timeout_sink.records[0].outcome

    assert timeout_outcome == "timeout"
    assert server_error_outcome != timeout_outcome
    assert not_found_outcome != timeout_outcome
    assert "ok" not in (server_error_outcome, not_found_outcome, timeout_outcome)
