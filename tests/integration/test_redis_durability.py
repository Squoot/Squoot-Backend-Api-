"""FR-037: a pending confirmation survives a process restart — proven against real Redis.

Requires a Redis instance **with the RediSearch module** reachable at ``CONCIERGE_REDIS_URL``
(default ``redis://localhost:16379`` for local runs). Skipped automatically if unreachable — this
suite is integration-tier, not part of the default unit run, and CI wires the same requirement.

**Deployment gap this test surfaces:** ``langgraph-checkpoint-redis`` (``AsyncRedisSaver``) uses
Redis JSON + ``FT.SEARCH`` to query checkpoints — RediSearch is architectural to the package, not a
configuration choice. Plain AWS ElastiCache for Redis (the engine ``DEPLOYMENT.md`` currently
specifies, "ElastiCache `t4g`, engine 7.1, no AUTH") does **not** bundle RediSearch. As specified
today, the P1 checkpointer cannot run against the planned infra — MemoryDB for Redis (which added
RediSearch-compatible search) or a self-managed Redis Stack image are the two ways to close this;
see the ``squoot-redis-checkpointer-needs-search`` memory. Confirmed locally: a plain
``redis:7-alpine`` container fails ``asetup()`` with ``unknown command 'FT._LIST'``.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from datetime import UTC, datetime

import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from concierge.brain.graph import build_graph
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

REDIS_URL = os.environ.get("CONCIERGE_TEST_REDIS_URL", "redis://localhost:16379")
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 17, 15, 0, tzinfo=UTC)
USER = Principal(user_id="u1")

HOLD_CALL = {
    "name": "hold_create_booking",
    "args": {
        # StubBackend's biz_salon_1 now spans two locations (ambiguous without a location_id) and
        # sells "Men's Haircut" / "Haircut & Beard Trim" — not the bare "Haircut" this fixture used
        # to say (stub data drift; a plain "Haircut" 400s as unrecognized, and biz_salon_1 without a
        # location_id 400s as ambiguous — either way the graph never reaches the confirmation gate).
        # biz_salon_2 has exactly one location and sells "Men's Haircut", so it hits neither.
        "business_id": "biz_salon_2",
        "service": "Men's Haircut",
        "staff_name": "Geoffrey",
        "start_at": SLOT.isoformat(),
    },
    "id": "call_hold_1",
    "type": "tool_call",
}


class ScriptedModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages, config=None, **kwargs):  # noqa: ANN001, ANN003, ANN201
        return self._responses.pop(0) if self._responses else AIMessage(content="ok")


async def _redis_reachable() -> bool:
    try:
        from langgraph.checkpoint.redis.aio import AsyncRedisSaver

        async with AsyncRedisSaver.from_conn_string(REDIS_URL) as saver:
            await saver.asetup()
        return True
    except Exception:
        return False


@pytest.fixture
async def redis_available():
    if not await _redis_reachable():
        pytest.skip(
            f"no Redis with RediSearch reachable at {REDIS_URL} — "
            "run: docker run -d -p 16379:6379 redis/redis-stack-server:latest"
        )


async def test_pending_confirmation_survives_a_new_saver_instance(redis_available) -> None:
    """A hold interrupts under one saver/process; a FRESH saver instance can still resume it.

    This is the actual claim behind FR-037 ("durable, resumable sessions"): the checkpoint must
    outlive the process, not just the connection. Using two independent ``AsyncRedisSaver`` context
    managers (rather than one held open across both halves) is what proves that — a single shared
    connection would only prove in-memory continuity.
    """
    from langgraph.checkpoint.redis.aio import AsyncRedisSaver

    thread_id = "u1:durability-test"
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread_id}}
    backend = StubBackend(now=NOW)

    # "Process 1": propose the hold, then the process/connection goes away.
    async with AsyncRedisSaver.from_conn_string(REDIS_URL) as saver1:
        await saver1.asetup()
        model = ScriptedModel([AIMessage(content="", tool_calls=[HOLD_CALL])])
        graph1 = build_graph(backend, checkpointer=saver1, model_factory=lambda t, tools: model)
        result = await graph1.ainvoke({"messages": [], "pending_confirmation": None}, config=config)
        assert "__interrupt__" in result

    # "Process 2": a brand-new saver instance, no shared state except Redis itself. A second
    # scripted response covers the agent's post-commit reply ("Booked!") — the graph always
    # returns to ``agent`` after ``confirm`` to close out the turn.
    async with AsyncRedisSaver.from_conn_string(REDIS_URL) as saver2:
        await saver2.asetup()
        model2 = ScriptedModel([AIMessage(content="Booked!")])
        graph2 = build_graph(backend, checkpointer=saver2, model_factory=lambda t, tools: model2)

        state = await graph2.aget_state(config)
        assert state.interrupts, "the pending confirmation did not survive the new saver instance"
        assert state.values["pending_confirmation"]["hold_id"]

        resumed = await graph2.ainvoke(Command(resume={"confirmed": True}), config=config)
        assert "__interrupt__" not in resumed

    bookings = await backend.my_bookings(USER)
    assert len(bookings) == 1
    assert bookings[0].staff_name == "Geoffrey"


async def test_persisted_conversation_carries_an_expiry_on_the_real_key(redis_available) -> None:
    """TC-009/FR-008/SC-004: assert against the REAL Redis key, not that ``ttl=`` was merely
    *received* by ``from_conn_string``. That weaker assertion would pass even if the library
    silently ignored the argument — see the module docstring on ``langgraph.checkpoint.redis``'s
    ``_apply_ttl_to_keys``. Here we go through ``checkpointer()`` itself (the actual production
    wiring in ``concierge.memory``), run one real turn, and read the TTL off the live key.
    """
    import redis.asyncio as redis_lib

    from concierge.config import get_settings
    from concierge.memory import checkpointer

    thread_id = f"u1:ttl-real-key-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread_id}}
    backend = StubBackend(now=NOW)

    get_settings.cache_clear()
    os.environ["CONCIERGE_REDIS_URL"] = REDIS_URL
    os.environ["CONCIERGE_CONVERSATION_TTL_MINUTES"] = "45"
    try:
        get_settings.cache_clear()
        async with checkpointer() as saver:
            model = ScriptedModel([AIMessage(content="hi there")])
            graph = build_graph(backend, checkpointer=saver, model_factory=lambda t, tools: model)
            await graph.ainvoke(
                {"messages": [("user", "hello")], "pending_confirmation": None}, config=config
            )
    finally:
        del os.environ["CONCIERGE_CONVERSATION_TTL_MINUTES"]
        get_settings.cache_clear()

    r = redis_lib.from_url(REDIS_URL)
    try:
        keys = await r.keys(f"checkpoint:{thread_id}:*")
        assert keys, "no checkpoint key was written for this thread — cannot assert its TTL"
        for key in keys:
            ttl_seconds = await r.ttl(key)
            # -2 = key missing, -1 = no expiry at all (persistent). Both are exactly what FR-008
            # forbids; a real expiry is any positive number of seconds.
            assert ttl_seconds > 0, f"{key!r} has no expiry (ttl={ttl_seconds})"
            assert ttl_seconds <= 45 * 60, (
                f"{key!r} TTL {ttl_seconds}s exceeds the configured 45min"
            )
    finally:
        await r.aclose()


async def test_reading_a_conversation_extends_its_expiry(redis_available) -> None:
    """TC-011/FR-010/SC-005: continued use of a conversation extends its expiry
    (``refresh_on_read``) — proven by letting real time pass, observing the TTL count down, then
    reading the conversation again and observing the TTL jump back up near the configured window
    rather than continuing to decay.

    A single turn writes one ``checkpoint:<thread>:<ns>:<checkpoint_id>`` key per superstep, but a
    read (``aget_state``) only touches the **latest** one — resolved indirectly via the saver's own
    ``checkpoint_latest:<thread>:<ns>`` pointer key, the same way the saver resolves it internally.
    Sampling an arbitrary key from ``KEYS checkpoint:*`` instead (there can be several) would flake:
    it might land on a non-latest checkpoint that a read never touches, showing no refresh and
    failing on a path that was never exercised — exactly the "weak assertion" trap this feature's
    tests are written to avoid.
    """
    import redis.asyncio as redis_lib

    from concierge.config import get_settings
    from concierge.memory import checkpointer

    thread_id = f"u1:ttl-refresh-on-read-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread_id}}
    backend = StubBackend(now=NOW)

    get_settings.cache_clear()
    os.environ["CONCIERGE_REDIS_URL"] = REDIS_URL
    os.environ["CONCIERGE_CONVERSATION_TTL_MINUTES"] = (
        "1"  # 60s, so a few seconds of decay is visible
    )
    try:
        get_settings.cache_clear()
        r = redis_lib.from_url(REDIS_URL)
        try:
            async with checkpointer() as saver:
                model = ScriptedModel([AIMessage(content="hi there")])
                graph = build_graph(
                    backend, checkpointer=saver, model_factory=lambda t, tools: model
                )
                await graph.ainvoke(
                    {"messages": [("user", "hello")], "pending_confirmation": None}, config=config
                )

                latest_pointer_keys = await r.keys(f"checkpoint_latest:{thread_id}:*")
                assert latest_pointer_keys, "no checkpoint was written for this thread"
                latest_key = await r.get(latest_pointer_keys[0])
                assert latest_key, "checkpoint_latest pointer is empty"

                ttl_after_write = await r.ttl(latest_key)
                assert ttl_after_write > 0

                await asyncio.sleep(3)
                ttl_before_read = await r.ttl(latest_key)
                assert ttl_before_read < ttl_after_write, "TTL should have decayed after 3s"

                await graph.aget_state(config)  # a read of the conversation

                ttl_after_read = await r.ttl(latest_key)
                assert ttl_after_read > ttl_before_read, (
                    "reading the conversation did not extend its expiry — refresh_on_read is not "
                    "taking effect"
                )
        finally:
            await r.aclose()
    finally:
        del os.environ["CONCIERGE_CONVERSATION_TTL_MINUTES"]
        get_settings.cache_clear()


async def test_confirmation_gate_state_outlives_the_hold_it_is_gating(redis_available) -> None:
    """TC-012/FR-011/SC-005: a turn paused at a confirmation gate (``__interrupt__``) persists
    state whose expiry outlives the hold's own ~5 minute TTL (``tools/contracts.py``,
    ``tools/backend.py:_hold_ttl_seconds``) by construction, at the production default — the
    checkpoint TTL (1440min/24h, ``DEFAULT_CONVERSATION_TTL_MINUTES``) is two-and-a-half orders of
    magnitude longer than the hold TTL (~5min = 300s). This proves the margin against the real
    persisted key rather than by comparing two numbers on paper.
    """
    import redis.asyncio as redis_lib

    from concierge.config import get_settings
    from concierge.memory import checkpointer

    thread_id = f"u1:ttl-outlives-hold-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread_id}}
    backend = StubBackend(now=NOW)
    hold_ttl_seconds = backend._hold_ttl_seconds

    get_settings.cache_clear()
    os.environ["CONCIERGE_REDIS_URL"] = REDIS_URL
    os.environ.pop("CONCIERGE_CONVERSATION_TTL_MINUTES", None)  # use the production default
    try:
        get_settings.cache_clear()
        async with checkpointer() as saver:
            model = ScriptedModel([AIMessage(content="", tool_calls=[HOLD_CALL])])
            graph = build_graph(backend, checkpointer=saver, model_factory=lambda t, tools: model)
            result = await graph.ainvoke(
                {"messages": [], "pending_confirmation": None}, config=config
            )
            assert "__interrupt__" in result, "expected the graph to pause at the confirmation gate"

        r = redis_lib.from_url(REDIS_URL)
        try:
            keys = await r.keys(f"checkpoint:{thread_id}:*")
            assert keys, "no checkpoint key was written for the paused turn"
            for key in keys:
                ttl_seconds = await r.ttl(key)
                assert ttl_seconds > 0
                assert ttl_seconds > hold_ttl_seconds, (
                    f"{key!r} TTL {ttl_seconds}s does not outlive the hold's own "
                    f"{hold_ttl_seconds}s lifetime"
                )
        finally:
            await r.aclose()
    finally:
        get_settings.cache_clear()


async def test_every_durable_persistence_path_carries_an_expiry(redis_available) -> None:
    """TC-018/INV-004: every code path that writes durable conversation state goes through
    ``concierge.memory.checkpointer()``, and that function has exactly two branches:

    1. ``redis_url`` set → ``AsyncRedisSaver`` with the TTL config wired (this module's other
       three tests prove that config actually bites, on a real key, with real decay/refresh).
    2. ``redis_url`` empty → ``InMemorySaver``, which is not durable: it holds no state across a
       process restart, so INV-004 ("no code path writes durable conversation state exempt from
       an expiry") does not apply to it — there is nothing durable there to be exempt.

    There is no third path — nothing in ``concierge.brain.graph`` or ``concierge.tools`` opens its
    own Redis/Postgres connection to persist conversation state outside this seam (the learned-memory
    Postgres store in this same package is a *separate* kind of state — preferences, not
    conversation/checkpoint state — and is an unimplemented seam until P4, so it writes nothing
    today). This test pins that shape: both branches are exercised, and the durable one is shown
    (again) to carry a real expiry; the non-durable one is shown to be exactly the stock
    ``InMemorySaver`` with no bypass path grafted in.
    """
    import redis.asyncio as redis_lib

    from concierge.config import get_settings
    from concierge.memory import checkpointer

    # Branch 1: durable (Redis) — carries an expiry.
    thread_id = f"u1:ttl-inv004-redis-branch-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread_id}}
    backend = StubBackend(now=NOW)

    get_settings.cache_clear()
    os.environ["CONCIERGE_REDIS_URL"] = REDIS_URL
    try:
        get_settings.cache_clear()
        async with checkpointer() as saver:
            model = ScriptedModel([AIMessage(content="hi there")])
            graph = build_graph(backend, checkpointer=saver, model_factory=lambda t, tools: model)
            await graph.ainvoke(
                {"messages": [("user", "hello")], "pending_confirmation": None}, config=config
            )

        r = redis_lib.from_url(REDIS_URL)
        try:
            # EVERY key family the saver writes, not just `checkpoint:*`. The library also writes
            # `checkpoint_write:*` (base.py) and a `write_keys_zset:*` registry (key_registry.py),
            # and the zset's TTL is applied on a best-effort path that only logs on failure — so a
            # glob of `checkpoint:*` alone would assert INV-004 over a third of the keys and pass
            # while conversation state sat in Redis forever. Confirmed against a live instance:
            # all three families exist for a real thread, ~10 keys per turn across them.
            families = ("checkpoint", "checkpoint_write", "write_keys_zset")
            seen: dict[str, list[bytes]] = {}
            for family in families:
                seen[family] = await r.keys(f"{family}:{thread_id}:*")
                assert seen[family], f"expected {family}:* keys for a durable thread"

            for family, keys in seen.items():
                ttls = {k: await r.ttl(k) for k in keys}
                bare = [k for k, t in ttls.items() if t <= 0]
                assert not bare, (
                    f"{len(bare)} {family}:* key(s) carry no expiry — durable conversation state "
                    f"exempt from INV-004: {bare[:3]}"
                )
        finally:
            await r.aclose()
    finally:
        get_settings.cache_clear()

    # Branch 2: non-durable (in-memory dev fallback) — deliberately out of INV-004's scope, since
    # nothing here survives the process. Confirmed to be the unmodified stock saver.
    from langgraph.checkpoint.memory import InMemorySaver

    os.environ["CONCIERGE_REDIS_URL"] = ""
    try:
        get_settings.cache_clear()
        async with checkpointer() as saver:
            assert isinstance(saver, InMemorySaver)
    finally:
        del os.environ["CONCIERGE_REDIS_URL"]
        get_settings.cache_clear()
