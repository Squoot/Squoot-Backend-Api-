"""WHERE the caller is: accuracy, last-known position, and the voice paths that carry both.

Three gaps, one chain:

1. A coarse fix ("somewhere within 3 km") searched with a tight radius excludes the caller's own
   street, so the fix's ACCURACY travels (``X-User-Location-Accuracy``, metres) beside the position
   — validated at both edges, forwarded on every voice path exactly like the position.
2. A turn with no live position (permission off, a client that sent none) searched everywhere. The
   last position the caller shared is remembered per user and stands in — stated as last-known,
   never as live.
3. The cascade voice path forwarded the position and DROPPED ``X-Timezone``, so the brain behind a
   cascade call could only date in UTC. The cascade (ADR-0012) was removed on 2026-10-12; the same
   guard now holds on the realtime stage builder, for both of its brain paths.

None of it is an authorization input: the position, its accuracy and the zone are all asserted by
the client and signed by nothing.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from concierge.config import LOCATION_ACCURACY_CONFIG_KEY, LOCATION_CONFIG_KEY
from concierge.location import (
    InMemoryLastLocationStore,
    RedisLastLocationStore,
    get_last_location_store,
    parse_accuracy,
    reset_last_location_store,
)
from concierge.tools import build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from concierge.transport.bridge import BrainBridge
from concierge.transport.runner import _location_accuracy_header

from .test_api import _configurable_for, _jwt
from .test_transport_bridge import FakeChatApp, _bridge, _collect, _sse_bytes

BRISBANE = (-27.4698, 153.0251)


class _Headers:
    def __init__(self, **headers: str) -> None:
        self.headers = {k.replace("_", "-"): v for k, v in headers.items()}


# --- the accuracy header, parsed identically at both edges ---------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("30", 30.0),
        (" 7500.5 ", 7500.5),
        ("100000", 100_000.0),  # inclusive upper bound
        ("0.5", 0.5),
        (None, None),
        ("", None),
        ("   ", None),
        ("abc", None),
        ("0", None),  # not positive: a fix of "zero metres" is a bug on the client
        ("-5", None),
        ("100001", None),  # beyond 100 km the device is saying "somewhere in this region"
        ("nan", None),  # survives float(); every comparison against it is false
        ("inf", None),
        ("-inf", None),
        ("1e999", None),
        ("30,40", None),
    ],
)
def test_the_accuracy_header_is_validated(raw: str | None, expected: float | None) -> None:
    assert parse_accuracy(raw) == expected


def test_the_voice_offer_reads_the_same_header() -> None:
    assert _location_accuracy_header(_Headers(x_user_location_accuracy="120")) == 120.0  # type: ignore[arg-type]
    assert _location_accuracy_header(_Headers(x_user_location_accuracy="junk")) is None  # type: ignore[arg-type]
    assert _location_accuracy_header(_Headers()) is None  # type: ignore[arg-type]


def test_a_valid_accuracy_reaches_the_graph_config_beside_the_position() -> None:
    configurable = _configurable_for(
        {
            "Authorization": f"Bearer {_jwt()}",
            "X-User-Location": "-27.4698,153.0251",
            "X-User-Location-Accuracy": "850",
        }
    )
    assert configurable[LOCATION_CONFIG_KEY] == BRISBANE
    assert configurable[LOCATION_ACCURACY_CONFIG_KEY] == 850.0


def test_an_invalid_accuracy_is_dropped_and_the_position_survives() -> None:
    configurable = _configurable_for(
        {
            "Authorization": f"Bearer {_jwt()}",
            "X-User-Location": "-27.4698,153.0251",
            "X-User-Location-Accuracy": "-1",
        }
    )
    assert configurable[LOCATION_CONFIG_KEY] == BRISBANE
    assert configurable[LOCATION_ACCURACY_CONFIG_KEY] is None


def test_an_accuracy_with_no_position_describes_nothing_and_is_dropped() -> None:
    configurable = _configurable_for(
        {"Authorization": f"Bearer {_jwt()}", "X-User-Location-Accuracy": "850"}
    )
    assert configurable[LOCATION_CONFIG_KEY] is None
    assert configurable[LOCATION_ACCURACY_CONFIG_KEY] is None


# --- the last-known store ------------------------------------------------------------------------


async def test_a_turn_with_a_position_remembers_it_per_user() -> None:
    _configurable_for(
        {
            "Authorization": f"Bearer {_jwt('u-remember')}",
            "X-User-Location": "-27.4698,153.0251",
            "X-User-Location-Accuracy": "850",
        }
    )
    remembered = await get_last_location_store().recall("u-remember")

    assert remembered is not None
    assert (remembered.lat, remembered.lng) == BRISBANE
    assert remembered.accuracy_m == 850.0
    assert await get_last_location_store().recall("someone-else") is None


async def test_a_turn_with_no_position_remembers_nothing() -> None:
    _configurable_for({"Authorization": f"Bearer {_jwt('u-quiet')}"})
    assert await get_last_location_store().recall("u-quiet") is None


async def test_a_store_outage_never_fails_the_turn() -> None:
    class _Broken:
        async def remember(self, *_a: Any) -> None:
            raise RuntimeError("redis down")

        async def recall(self, _u: str) -> None:
            raise RuntimeError("redis down")

    reset_last_location_store(_Broken())  # type: ignore[arg-type]
    configurable = _configurable_for(
        {"Authorization": f"Bearer {_jwt()}", "X-User-Location": "-27.4698,153.0251"}
    )
    assert configurable[LOCATION_CONFIG_KEY] == BRISBANE


async def test_the_in_memory_store_expires_after_its_ttl() -> None:
    now = [1000.0]
    store = InMemoryLastLocationStore(ttl_seconds=60, clock=lambda: now[0])
    await store.remember("u1", BRISBANE, None)

    now[0] += 59
    assert await store.recall("u1") is not None
    now[0] += 2
    assert await store.recall("u1") is None


class _FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, tuple[str, int | None]] = {}

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.data[key] = (value, ex)

    async def get(self, key: str) -> bytes | None:
        entry = self.data.get(key)
        return entry[0].encode() if entry else None


async def test_the_redis_store_uses_the_documented_key_and_a_ttl() -> None:
    redis = _FakeRedis()
    store = RedisLastLocationStore(redis, ttl_seconds=259_200)
    await store.remember("u1", BRISBANE, 800.0)

    assert list(redis.data) == ["concierge:lastloc:u1"]
    assert redis.data["concierge:lastloc:u1"][1] == 259_200, "no expiry: retained forever"
    recalled = await store.recall("u1")
    assert recalled is not None and recalled.accuracy_m == 800.0
    assert await store.recall("nobody") is None


async def test_a_corrupt_redis_value_reads_as_no_location() -> None:
    redis = _FakeRedis()
    redis.data["concierge:lastloc:u1"] = ("{not json", 1)
    assert await RedisLastLocationStore(redis, 60).recall("u1") is None


def test_the_ttl_is_a_setting_defaulting_to_three_days() -> None:
    from concierge.config import Settings

    assert Settings().last_location_ttl_seconds == 3 * 24 * 3600


# --- where_am_i: live vs last-known --------------------------------------------------------------


def _where(config_extra: dict[str, Any] | None = None) -> Any:
    tool = {t.name: t for t in build_tools(StubBackend())}["where_am_i"]
    configurable: dict[str, Any] = {PRINCIPAL_CONFIG_KEY: Principal(user_id="u1")}
    configurable.update(config_extra or {})
    return tool.ainvoke({}, config={"configurable": configurable})


async def test_where_am_i_says_device_for_a_live_position() -> None:
    result = await _where({LOCATION_CONFIG_KEY: BRISBANE})
    assert result["source"] == "device"
    assert "age_hours" not in result


async def test_where_am_i_falls_back_to_last_known_with_its_age() -> None:
    store = InMemoryLastLocationStore()
    reset_last_location_store(store)
    await store.remember("u1", BRISBANE, None)
    store._table["u1"] = type(store._table["u1"])(*BRISBANE, None, time.time() - 5 * 3600)

    result = await _where()

    assert result["known"] is True
    assert result["source"] == "last_known"
    assert result["age_hours"] == pytest.approx(5.0, abs=0.1)
    assert (result["latitude"], result["longitude"]) == BRISBANE


async def test_a_live_position_outranks_a_remembered_one() -> None:
    store = InMemoryLastLocationStore()
    reset_last_location_store(store)
    await store.remember("u1", (1.0, 2.0), None)

    result = await _where({LOCATION_CONFIG_KEY: BRISBANE})
    assert result["source"] == "device"
    assert result["latitude"] == BRISBANE[0]


async def test_where_am_i_is_unknown_when_nothing_is_known_anywhere() -> None:
    assert await _where() == {"known": False}


# --- the voice bridge, and every path behind it --------------------------------------------------


async def test_the_bridge_sends_accuracy_only_beside_a_position() -> None:
    app = FakeChatApp()
    app.script_frames(_sse_bytes("done", {"session_id": "s1"}))
    bridge = _bridge(app)

    await _collect(
        bridge,
        session_id="s1",
        bearer_token="t",
        message="hi",
        user_location=BRISBANE,
        location_accuracy_m=850.0,
    )
    headers = app.requests[0]["headers"]
    assert headers["x-user-location"] == "-27.4698,153.0251"
    assert headers["x-user-location-accuracy"] == "850"
    assert app.requests[0]["json"] == {"session_id": "s1", "message": "hi"}


async def test_the_bridge_never_sends_an_accuracy_with_no_position() -> None:
    app = FakeChatApp()
    app.script_frames(_sse_bytes("done", {"session_id": "s1"}))
    bridge: BrainBridge = _bridge(app)

    await _collect(bridge, session_id="s1", bearer_token="t", message="hi", location_accuracy_m=5.0)
    assert "x-user-location-accuracy" not in app.requests[0]["headers"]


class _CapturingBridge:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def iter_turn(self, session_id: str, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return
        yield  # pragma: no cover


async def test_a_delegation_forwards_position_accuracy_and_timezone() -> None:
    from concierge.transport.delegation import _run_delegation

    bridge = _CapturingBridge()
    await _run_delegation(
        bridge=bridge,  # type: ignore[arg-type]
        session_id="s1",
        bearer_token="t",
        request_text="a barber",
        user_location=BRISBANE,
        caller_timezone="Australia/Brisbane",
        location_accuracy_m=850.0,
    )
    sent = bridge.calls[0]
    assert (sent["user_location"], sent["location_accuracy_m"]) == (BRISBANE, 850.0)
    assert sent["caller_timezone"] == "Australia/Brisbane"


async def test_a_gate_answer_forwards_position_accuracy_and_timezone() -> None:
    from concierge.transport.gate_answer import _run_gate_answer

    bridge = _CapturingBridge()
    await _run_gate_answer(
        bridge=bridge,  # type: ignore[arg-type]
        session_id="s1",
        bearer_token="t",
        verbatim_answer="yes",
        previous_turn_interrupted=False,
        user_location=BRISBANE,
        location_accuracy_m=850.0,
        caller_timezone="Australia/Brisbane",
    )
    sent = bridge.calls[0]
    assert (sent["user_location"], sent["location_accuracy_m"]) == (BRISBANE, 850.0)
    assert sent["caller_timezone"] == "Australia/Brisbane"


def _capture_realtime_registrations(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    """Record what the REAL ``realtime_stages`` hands each brain-calling tool when it registers
    it — the delegation and the gate answer, the only two voice paths that reach ``/v1/chat``."""
    import concierge.transport.pipeline as pipeline_module

    captured: dict[str, dict[str, Any]] = {}
    real_delegation = pipeline_module.register_ask_the_concierge
    real_gate_answer = pipeline_module.register_submit_gate_answer

    def _delegation(llm: Any, **kwargs: Any) -> None:
        captured["ask_the_concierge"] = kwargs
        real_delegation(llm, **kwargs)

    def _gate_answer(llm: Any, **kwargs: Any) -> None:
        captured["submit_gate_answer"] = kwargs
        real_gate_answer(llm, **kwargs)

    monkeypatch.setattr(pipeline_module, "register_ask_the_concierge", _delegation)
    monkeypatch.setattr(pipeline_module, "register_submit_gate_answer", _gate_answer)
    return captured


async def test_the_realtime_stages_carry_the_zone_and_accuracy_to_both_brain_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``realtime_stages`` is where a session's position, accuracy and zone become the delegation's
    and the gate answer's — the place the removed cascade's own stage builder once lost the zone.
    Built through the real factory (only the vendor WebSocket probe is patched)."""
    pytest.importorskip("aiortc")
    from .test_transport_pipeline import _realtime_stages

    captured = _capture_realtime_registrations(monkeypatch)
    await _realtime_stages(
        monkeypatch,
        user_location=BRISBANE,
        location_accuracy_m=850.0,
        caller_timezone="Australia/Brisbane",
    )

    assert set(captured) == {"ask_the_concierge", "submit_gate_answer"}, "a path was not built"
    for path, kwargs in captured.items():
        assert kwargs["user_location"] == BRISBANE, path
        assert kwargs["location_accuracy_m"] == 850.0, path
        assert kwargs["caller_timezone"] == "Australia/Brisbane", f"{path} dropped the zone"
