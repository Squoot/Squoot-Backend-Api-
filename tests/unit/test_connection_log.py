"""The connection and per-turn records (``brain-voice-warm-path`` FR-022, FR-023, INV-007; TC-023,
TC-024, TC-033).

Read from the application log, as an operator reads them. The clients are the brain's own, on a
real socket to a loopback server (``_fake_http``); the bedrock-runtime records come off a real
boto3 client's urllib3 pool.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

import concierge.api as api
from concierge.api.warm_up import warm_up
from concierge.brain.graph import build_graph
from concierge.observability import connections
from concierge.observability.connections import model_tier, turn_timing
from concierge.tools import build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.backend_http import HttpBackend
from concierge.tools.contracts import Booking, BookingStatus
from concierge.tools.principal import Principal

from ._a2ui import book
from ._fake_http import FakeHttpServer, tool_call_reply
from ._warm_path import (
    CONNECTIONS_LOGGER,
    WARM_UP_LOGGER,
    jwt,
    lines,
    openai_env,
    reset_model_state,
)

NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _fresh(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    caplog.set_level(logging.INFO)
    reset_model_state()
    yield
    reset_model_state()


def _turn_records(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [x for x in lines(caplog, CONNECTIONS_LOGGER) if x.startswith("turn pre-model")]


def _opened(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [x for x in lines(caplog, CONNECTIONS_LOGGER) if x.startswith("outbound connection")]


# --- TC-023 ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("destination", "tier", "label"),
    [
        ("model", "fast", "model:fast"),
        ("model", "deep", "model:deep"),
        ("squoot_be", None, "squoot_be"),
    ],
)
async def test_each_new_connection_is_logged_once_with_its_destination_class(
    caplog: pytest.LogCaptureFixture, destination: Any, tier: str | None, label: str
) -> None:
    """FR-022: a client that opens a connection and then reuses it writes exactly one record,
    naming the destination class. The reuse writes nothing."""
    with FakeHttpServer() as server:
        async with connections.async_client(destination, 90.0) as client:
            for _ in range(3):
                if tier is None:
                    await client.get(f"{server.url}/v1/auth/me")
                else:
                    with model_tier(tier):
                        await client.get(f"{server.url}/v1/models")

    assert server.connections == 1
    assert _opened(caplog) == [f"outbound connection opened destination={label}"]


def test_the_runtime_surface_logs_its_connections_and_its_first_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """FR-022, FR-023 on bedrock-runtime: a real boto3 client's new connection is one record
    naming its tier, read off urllib3's own pool log without raising that log's level for anyone
    else; and the turn's first request is recorded as having opened it. The next request reuses
    it: no record, and a turn whose first request reused one says so."""
    import boto3

    pool_log = logging.getLogger("urllib3.connectionpool")
    with FakeHttpServer() as server:
        client = boto3.client(
            "bedrock-runtime",
            region_name="us-east-1",
            endpoint_url=server.url,
            aws_access_key_id="test",
            aws_secret_access_key="test",
        )
        connections.record_runtime_connections(client)

        def call() -> None:
            try:
                client.list_async_invokes(maxResults=1)
            except Exception:  # noqa: BLE001, S110 - the fake answers 404; only the wire matters
                pass

        with turn_timing("cold", time.monotonic()), model_tier("fast"):
            call()
        with turn_timing("warm", time.monotonic()), model_tier("fast"):
            call()

    assert server.connections == 1
    assert _opened(caplog) == ["outbound connection opened destination=model:fast"]
    cold, warm = _turn_records(caplog)
    assert cold.startswith("turn pre-model turn=cold") and cold.endswith("=opened")
    assert warm.startswith("turn pre-model turn=warm") and warm.endswith("=reused")
    # urllib3's own DEBUG lines (one is a request line with its path) still reach no handler.
    assert not [r for r in caplog.records if r.name == "urllib3.connectionpool"]
    assert pool_log.getEffectiveLevel() == logging.DEBUG


# --- TC-024 ---------------------------------------------------------------------------------------


async def test_each_turn_records_its_pre_model_time_and_connection_reuse(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """FR-023: through ``/v1/chat``, the cold first turn on a process records that its first model
    request opened a connection, the warm one after it that it reused one, both with a pre-model
    time; a turn that never reached the model records none."""
    with FakeHttpServer() as provider:
        openai_env(monkeypatch, provider.url)
        app = api.create_app(graph=build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver()))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://brain.test"
        ) as client:
            for body in (
                {"session_id": "s1", "message": "hi"},
                {"session_id": "s1", "message": "hi again"},
                {"session_id": "s1", "a2ui_action": book("gone")},
            ):
                response = await client.post(
                    "/v1/chat",
                    headers={
                        "Authorization": f"Bearer {jwt('u1')}",
                        "X-Modality": "voice",
                        "X-Turn-Id": f"turn{len(_turn_records(caplog)) + 1}",
                    },
                    json=body,
                )
                assert response.status_code == 200

    cold, warm, none = _turn_records(caplog)
    fields = [dict(p.split("=", 1) for p in x.split()[2:]) for x in (cold, warm, none)]
    assert [f["turn"] for f in fields] == ["turn1", "turn2", "turn3"]
    assert [f["first_model_connection"] for f in fields] == ["opened", "reused", "none"]
    assert int(fields[0]["pre_model_ms"]) >= 0 and int(fields[1]["pre_model_ms"]) >= 0
    assert fields[2]["pre_model_ms"] == "-"


# --- TC-033 ---------------------------------------------------------------------------------------

NAME = "Zebedee"
ZONE = "Pacific/Chatham"
TOKEN_SUB = "caller-zxq-7781"
REF = "SQ_ZXQ1"
WORDS = "please book the zxqtrim for Zebedee"
CALLER_VALUES = (NAME, ZONE, TOKEN_SUB, REF, WORDS, "zxqtrim")


def _carries_caller_data(record: str) -> bool:
    return any(value.lower() in record.lower() for value in CALLER_VALUES)


def _new_records(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Every record this feature added: connections, turns, warm-up steps, the context line."""
    return [
        *lines(caplog, CONNECTIONS_LOGGER),
        *lines(caplog, WARM_UP_LOGGER),
        *[x for x in lines(caplog, "concierge.api") if x.startswith("voice context duration")],
    ]


async def test_the_new_log_records_carry_no_caller_data(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """INV-007: a caller whose name, zone, token subject, booking and words are all distinctive,
    through warm-up, a turn that reads the backend, and a caller-context request. The new records
    are written, and carry none of those values."""
    booking = Booking(
        booking_ref=REF,
        business_id="biz_salon_1",
        business_name="Sharp and Co. Barbers",
        location_id="loc_bne_valley",
        timezone="Australia/Brisbane",
        service="Men's Haircut",
        staff_name="Devon",
        start_at=NOW + timedelta(days=1),
        end_at=NOW + timedelta(days=1),
        status=BookingStatus.CONFIRMED,
    )
    with (
        FakeHttpServer() as provider,
        FakeHttpServer(
            profile={"first_name": NAME, "timezone": ZONE},
            json_routes={"/v1/me/appointments": []},
        ) as squoot_be,
    ):
        openai_env(monkeypatch, provider.url)
        backend = HttpBackend(base_url=squoot_be.url)

        async def own_bookings(principal: Principal, *_a: Any, **_k: Any) -> list[Booking]:
            await backend._get("my_bookings", "/v1/me/appointments", principal)
            return [booking]

        monkeypatch.setattr(backend, "my_bookings", own_bookings)
        await warm_up(build_tools(backend))
        provider.replies = [tool_call_reply("my_bookings", {}, "call_zxq")]
        app = api.create_app(
            graph=build_graph(backend, checkpointer=InMemorySaver()), backend=backend
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://brain.test"
        ) as client:
            bearer = {"Authorization": f"Bearer {jwt(TOKEN_SUB)}", "X-Timezone": ZONE}
            turn = await client.post(
                "/v1/chat",
                headers={**bearer, "X-Modality": "voice"},
                json={"session_id": str(uuid.uuid4()), "message": WORDS},
            )
            context = await client.get("/v1/voice/context", headers=bearer)

    assert turn.status_code == context.status_code == 200
    assert context.json()["display_name"] == NAME, "control: the caller's values were in play"
    written = _new_records(caplog)
    assert any(x.startswith("turn pre-model") for x in written)
    assert any(x.startswith("warm-up finished") for x in written)
    assert any("destination=squoot_be" in x for x in written)
    assert any(x.startswith("voice context duration") for x in written)
    assert not [x for x in written if _carries_caller_data(x)]


def test_positive_control_the_detector_catches_an_injected_caller_value(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The detector above can fail: a record of the same shape with one caller value in it is
    caught."""
    logging.getLogger(CONNECTIONS_LOGGER).info(
        "turn pre-model turn=%s pre_model_ms=%d first_model_connection=%s", NAME, 3, "reused"
    )

    assert [x for x in _new_records(caplog) if _carries_caller_data(x)]
