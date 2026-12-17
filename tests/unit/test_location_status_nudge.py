"""``X-User-Location-Status``: why there is no precise position, and the one Settings tip it earns.

iOS sends exactly one of ``off`` (permission denied or restricted, or location services disabled),
``approximate`` (reduced accuracy, beside the approximate ``X-User-Location``) or ``unavailable``
(permission on, no fix in time) — and nothing at all with a precise fix. The product wants the
concierge to say that turning location on makes search more precise, but a tip repeated every turn
is nagging, so it is given at most ONCE per call, and never when the caller named a place.

Read like the accuracy beside it: validated at both edges, forwarded on every voice path, a hint
and never an authorization input.
"""

from __future__ import annotations

from typing import Any

import pytest

from concierge.config import (
    LOCATION_CONFIG_KEY,
    LOCATION_STATUS_CONFIG_KEY,
)
from concierge.location import parse_location_status
from concierge.tools import build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from concierge.transport.runner import _location_status_header

from .test_api import _configurable_for, _jwt
from .test_category_search import FakeSquoot
from .test_location_chain import BRISBANE, _CapturingBridge, _Headers
from .test_transport_bridge import FakeChatApp, _bridge, _collect, _sse_bytes

SETTINGS = "Settings"


# --- the header, parsed identically at both edges -------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("off", "off"),
        ("approximate", "approximate"),
        ("unavailable", "unavailable"),
        (" Approximate ", "approximate"),
        ("OFF", "off"),
        ("precise", None),  # never sent with a precise fix; an unknown value is ignored
        ("on", None),
        ("", None),
        (None, None),
    ],
)
def test_the_status_header_is_validated(raw: str | None, expected: str | None) -> None:
    assert parse_location_status(raw) == expected


def test_the_voice_offer_reads_the_same_header() -> None:
    assert _location_status_header(_Headers(x_user_location_status="off")) == "off"  # type: ignore[arg-type]
    assert _location_status_header(_Headers(x_user_location_status="junk")) is None  # type: ignore[arg-type]
    assert _location_status_header(_Headers()) is None  # type: ignore[arg-type]


def test_the_text_api_puts_a_valid_status_in_the_graph_config() -> None:
    configurable = _configurable_for(
        {"Authorization": f"Bearer {_jwt()}", "X-User-Location-Status": "off"}
    )
    assert configurable[LOCATION_STATUS_CONFIG_KEY] == "off"


def test_the_text_api_ignores_an_unknown_status() -> None:
    configurable = _configurable_for(
        {"Authorization": f"Bearer {_jwt()}", "X-User-Location-Status": "precise"}
    )
    assert configurable[LOCATION_STATUS_CONFIG_KEY] is None


# --- every voice path forwards it ----------------------------------------------------------------


async def test_the_bridge_sends_the_status_even_with_no_position() -> None:
    """``off`` and ``unavailable`` arrive WITHOUT a position — that is the whole point of them."""
    app = FakeChatApp()
    app.script_frames(_sse_bytes("done", {"session_id": "s1"}))
    await _collect(
        _bridge(app), session_id="s1", bearer_token="t", message="hi", location_status="off"
    )
    assert app.requests[0]["headers"]["x-user-location-status"] == "off"


async def test_the_bridge_sends_no_status_when_there_is_none() -> None:
    app = FakeChatApp()
    app.script_frames(_sse_bytes("done", {"session_id": "s1"}))
    await _collect(_bridge(app), session_id="s1", bearer_token="t", message="hi")
    assert "x-user-location-status" not in app.requests[0]["headers"]


async def test_a_delegation_and_a_gate_answer_forward_the_status() -> None:
    from concierge.transport.delegation import _run_delegation
    from concierge.transport.gate_answer import _run_gate_answer

    bridge = _CapturingBridge()
    await _run_delegation(
        bridge=bridge,  # type: ignore[arg-type]
        session_id="s1",
        bearer_token="t",
        request_text="a barber",
        user_location=None,
        caller_timezone=None,
        location_status="off",
    )
    await _run_gate_answer(
        bridge=bridge,  # type: ignore[arg-type]
        session_id="s1",
        bearer_token="t",
        verbatim_answer="yes",
        previous_turn_interrupted=False,
        user_location=None,
        location_status="off",
    )
    assert [c["location_status"] for c in bridge.calls] == ["off", "off"]


async def test_the_realtime_stages_carry_the_status_to_both_brain_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("aiortc")
    from .test_location_chain import _capture_realtime_registrations
    from .test_transport_pipeline import _realtime_stages

    captured = _capture_realtime_registrations(monkeypatch)
    await _realtime_stages(monkeypatch, location_status="approximate")

    assert set(captured) == {"ask_the_concierge", "submit_gate_answer"}, "a path was not built"
    assert {path: kwargs["location_status"] for path, kwargs in captured.items()} == {
        "ask_the_concierge": "approximate",
        "submit_gate_answer": "approximate",
    }


# --- the tip, once per call ----------------------------------------------------------------------


def _config(
    *, status: str | None, position: tuple[float, float] | None = None, thread: str = "u1:call-1"
) -> dict[str, Any]:
    configurable: dict[str, Any] = {
        PRINCIPAL_CONFIG_KEY: Principal(user_id="u1", access_token="t"),
        "thread_id": thread,
        LOCATION_STATUS_CONFIG_KEY: status,
    }
    if position is not None:
        configurable[LOCATION_CONFIG_KEY] = position
    return {"configurable": configurable}


async def _search(backend: Any, config: dict[str, Any], **args: Any) -> Any:
    tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}
    return await tools["search_providers"].ainvoke(args, config=config)


class TestLocationOff:
    async def test_the_ask_for_a_suburb_carries_the_settings_tip(self) -> None:
        result = await _search(StubBackend(), _config(status="off"), category="Barbershops")

        assert isinstance(result, str)
        assert "suburb or city" in result
        assert SETTINGS in result and "location" in result

    async def test_the_tip_is_given_once_per_call(self) -> None:
        backend = StubBackend()
        await _search(backend, _config(status="off"), category="Barbershops")
        again = await _search(backend, _config(status="off"), category="Barbershops")

        assert "suburb or city" in again, "the question itself must still be asked"
        assert SETTINGS not in again, "the tip was repeated in the same call"

    async def test_a_new_call_may_give_it_again(self) -> None:
        backend = StubBackend()
        await _search(backend, _config(status="off"), category="Barbershops")
        other = await _search(
            backend, _config(status="off", thread="u1:call-2"), category="Barbershops"
        )
        assert SETTINGS in other

    async def test_a_named_place_is_searched_with_no_tip(self) -> None:
        result = await _search(
            StubBackend(), _config(status="off"), category="Barbershops", area="Brisbane"
        )
        assert isinstance(result, list) and result
        assert SETTINGS not in str(result)


class TestLocationUnavailable:
    async def test_it_just_asks_for_the_suburb(self) -> None:
        result = await _search(StubBackend(), _config(status="unavailable"), category="Barbershops")
        assert isinstance(result, str) and "suburb or city" in result
        assert SETTINGS not in result


class TestLocationApproximate:
    async def test_it_searches_as_normal_and_may_mention_precise_location_once(self) -> None:
        backend = FakeSquoot().backend()
        config = _config(status="approximate", position=BRISBANE)

        first = await _search(backend, config, category="Barbershops")
        second = await _search(backend, config, category="Barbershops")

        assert first["providers"], "an approximate position is still searched"
        assert "precise location" in first["searched"] and SETTINGS in first["searched"]
        assert "precise location" not in second["searched"], "the tip was repeated"

    async def test_a_named_place_gets_no_tip_and_does_not_use_up_the_one(self) -> None:
        backend = FakeSquoot().backend()
        config = _config(status="approximate", position=BRISBANE)

        named = await _search(backend, config, category="Barbershops", area="Newstead")
        near = await _search(backend, config, category="Barbershops")

        assert "precise location" not in named["searched"]
        assert "precise location" in near["searched"]

    async def test_a_precise_fix_gets_no_tip(self) -> None:
        result = await _search(
            FakeSquoot().backend(), _config(status=None, position=BRISBANE), category="Barbershops"
        )
        assert "precise location" not in result["searched"]


async def test_the_ledger_failing_means_no_tip_never_a_failed_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concierge import location

    class _Broken:
        async def first(self, *_a: Any) -> bool:
            raise ConnectionError("redis down")

    monkeypatch.setattr(location, "get_nudge_ledger", lambda: _Broken())
    monkeypatch.setattr("concierge.tools.get_nudge_ledger", lambda: _Broken())
    result = await _search(StubBackend(), _config(status="off"), category="Barbershops")
    assert isinstance(result, str) and "suburb or city" in result
    assert SETTINGS not in result


async def test_the_redis_ledger_sets_once_with_nx_and_a_ttl() -> None:
    from concierge.location import RedisNudgeLedger

    class _FakeRedis:
        def __init__(self) -> None:
            self.keys: dict[str, str] = {}
            self.calls: list[tuple[str, dict[str, Any]]] = []

        async def set(self, key: str, value: str, **kwargs: Any) -> bool | None:
            self.calls.append((key, kwargs))
            if kwargs.get("nx") and key in self.keys:
                return None
            self.keys[key] = value
            return True

    redis = _FakeRedis()
    ledger = RedisNudgeLedger(redis, ttl_seconds=86400)

    assert await ledger.first("u1:call-1", "location_off") is True
    assert await ledger.first("u1:call-1", "location_off") is False
    assert await ledger.first("u1:call-2", "location_off") is True
    key, kwargs = redis.calls[0]
    assert key == "concierge:nudge:u1:call-1:location_off"
    assert kwargs == {"nx": True, "ex": 86400}
