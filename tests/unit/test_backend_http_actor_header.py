"""Activity log (Orkateq/squoot#1995): every backend call the concierge makes says it is the concierge's.

The backend records an action taken with ``X-Squoot-Actor: concierge`` as "Squoot …" rather than
"You …". The header is display-only: it never changes what a request may do (the backend's
INV-002), so it rides every request on the one shared request path, reads included, rather than
being added call site by call site where a new write could forget it.

Every request goes through the real ``HttpxTransport`` into ``httpx.MockTransport``, so the headers
asserted are the ones that would leave the process.
"""

from __future__ import annotations

from typing import Any

import httpx

from concierge.tools.backend_http import (
    ACTOR_HEADER,
    ACTOR_HEADER_VALUE,
    HttpBackend,
    HttpxTransport,
)
from concierge.tools.principal import Principal

BASE = "http://be.test"
ALICE = Principal(user_id="usr_alice", access_token="tok-alice")


class Server:
    """Answers every request with an empty JSON object and remembers it."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(200, json={}, headers={"ETag": '"v1"'})


def make_backend(server: Server) -> HttpBackend:
    transport = HttpxTransport(
        session_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(server))
    )
    return HttpBackend(base_url=BASE, transport=transport)


def test_the_header_is_the_exact_name_and_value_the_backend_reads() -> None:
    # The backend matches the value exactly: `Concierge` or `ai` record the action as the user's.
    assert ACTOR_HEADER == "X-Squoot-Actor"
    assert ACTOR_HEADER_VALUE == "concierge"


async def test_reads_writes_and_deletes_on_the_shared_path_all_carry_the_actor_header() -> None:
    server = Server()
    backend = make_backend(server)

    await backend._get("t", "/v1/x", ALICE)
    await backend._post("t", "/v1/x", ALICE, {"a": 1}, extra_headers={"Idempotency-Key": "k1"})
    await backend._delete("t", "/v1/x", ALICE)

    assert [r.method for r in server.requests] == ["GET", "POST", "DELETE"]
    for request in server.requests:
        assert request.headers["X-Squoot-Actor"] == "concierge"
        # Alongside the caller's own credential, never instead of it.
        assert request.headers["Authorization"] == "Bearer tok-alice"
    assert server.requests[1].headers["Idempotency-Key"] == "k1"


async def test_the_calendar_item_path_carries_the_actor_header_too() -> None:
    server = Server()
    backend = make_backend(server)
    body: Any = {"title": "Gym"}

    await backend._send_item("GET", "t", "/v1/me/calendar/items/1", ALICE)
    await backend._send_item("PATCH", "t", "/v1/me/calendar/items/1", ALICE, body=body)

    assert len(server.requests) == 2
    for request in server.requests:
        assert request.headers["X-Squoot-Actor"] == "concierge"
        assert request.headers["Authorization"] == "Bearer tok-alice"


async def test_an_extra_header_cannot_replace_the_actor() -> None:
    server = Server()
    backend = make_backend(server)

    await backend._post("t", "/v1/x", ALICE, {"a": 1}, extra_headers={"X-Squoot-Actor": "user"})

    (post,) = server.requests
    assert post.headers.get_list("X-Squoot-Actor") == ["concierge"]
