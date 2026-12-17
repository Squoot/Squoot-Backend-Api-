"""FR-008/FR-009/FR-010/INV-004: ``checkpointer()`` passes the TTL config through.

This suite is deliberately shallow — it asserts the *call shape*, not that Redis actually applies an
expiry. The spec calls that assertion weak on its own: it would pass even if the library silently
ignored the ``ttl`` kwarg. The real proof — a live key in Redis carrying an expiry, extended on
reuse, outliving a confirmation hold — is TC-009/TC-011/TC-012 in
``tests/integration/test_redis_durability.py`` against a real RediSearch-capable Redis. These unit
tests exist only to pin the wiring (the settings value reaches the saver, unmangled) and the
InMemorySaver/INV-004 reasoning, both of which don't need a live Redis to check.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from concierge.config import DEFAULT_CONVERSATION_TTL_MINUTES, get_settings
from concierge.memory import checkpointer


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


async def test_checkpointer_passes_default_ttl_and_refresh_on_read(monkeypatch) -> None:
    """TC-009/TC-011 (weak half): the settings TTL reaches ``from_conn_string`` as
    ``{"default_ttl": <minutes>, "refresh_on_read": True}`` — the shape ``_apply_ttl_to_keys``
    requires, and the flag FR-010 depends on. The strong half (a real key actually expiring, and
    actually refreshing) is proven against live Redis in the integration suite — this only proves
    the value is not lost or mistranslated on the way there.
    """
    monkeypatch.setenv("CONCIERGE_REDIS_URL", "redis://x:6379")
    monkeypatch.setenv("CONCIERGE_CONVERSATION_TTL_MINUTES", "90")
    get_settings.cache_clear()

    saver = AsyncMock()
    saver.asetup = AsyncMock()

    @asynccontextmanager
    async def fake_from_conn_string(*args: Any, **kwargs: Any):
        fake_from_conn_string.captured_kwargs = kwargs  # type: ignore[attr-defined]
        yield saver

    with patch(
        "langgraph.checkpoint.redis.aio.AsyncRedisSaver.from_conn_string",
        side_effect=fake_from_conn_string,
    ):
        async with checkpointer() as cp:
            assert cp is saver

    captured = fake_from_conn_string.captured_kwargs  # type: ignore[attr-defined]
    assert captured["ttl"] == {"default_ttl": 90, "refresh_on_read": True}
    # -1 is the library's sentinel for "remove the TTL" (persistent key) — the value that must
    # never be reached from configured settings (see _apply_ttl_to_keys docstring).
    assert captured["ttl"]["default_ttl"] != -1


async def test_checkpointer_uses_the_bounded_default_when_unconfigured(monkeypatch) -> None:
    """FR-009/INV-003: an unset TTL still yields the bounded default, not an unbounded one."""
    monkeypatch.setenv("CONCIERGE_REDIS_URL", "redis://x:6379")
    monkeypatch.delenv("CONCIERGE_CONVERSATION_TTL_MINUTES", raising=False)
    get_settings.cache_clear()

    saver = AsyncMock()
    saver.asetup = AsyncMock()

    @asynccontextmanager
    async def fake_from_conn_string(*args: Any, **kwargs: Any):
        fake_from_conn_string.captured_kwargs = kwargs  # type: ignore[attr-defined]
        yield saver

    with patch(
        "langgraph.checkpoint.redis.aio.AsyncRedisSaver.from_conn_string",
        side_effect=fake_from_conn_string,
    ):
        async with checkpointer():
            pass

    captured = fake_from_conn_string.captured_kwargs  # type: ignore[attr-defined]
    assert captured["ttl"]["default_ttl"] == DEFAULT_CONVERSATION_TTL_MINUTES


async def test_in_memory_fallback_is_out_of_inv004_scope_not_exempt_from_it(monkeypatch) -> None:
    """INV-004 ("no code path writes durable conversation state exempt from an expiry"): the
    ``InMemorySaver`` dev fallback (empty ``redis_url``) holds no state across a process restart —
    it is not durable storage, so it is out of scope for INV-004 rather than a silent exemption
    from it. This test pins that reasoning: the fallback path is exercised and produces exactly the
    stock ``InMemorySaver`` with no TTL machinery grafted on (there is nothing durable to expire).
    """
    from langgraph.checkpoint.memory import InMemorySaver

    monkeypatch.setenv("CONCIERGE_REDIS_URL", "")
    get_settings.cache_clear()

    async with checkpointer() as cp:
        assert isinstance(cp, InMemorySaver)
