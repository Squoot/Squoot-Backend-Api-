"""Startup warm-up: the API process readies the turn path before it takes its first request
(``brain-voice-warm-path`` FR-008-FR-012, FR-024).

The first turn after a deploy or a scale-out paid for setup that no later turn pays: it built each
tier's models, minted the Bedrock mantle bearer, opened the first connection to the provider and
imported the tracing code. The mint ran on the event loop, so every other turn on the process
waited for it too. Startup now does all of it first, and the first turn finds it done (FR-012).

**Degrade-only (FR-010, INV-006).** A step can fail: an unreachable provider, no cloud credentials,
a tier with no usable model, a failed import. The failure is logged and the step's work is left to
first use, exactly as before. It never stops the process starting. This is the same rule the
coverage warmer beside it follows: startup must not depend on anything answering.

**Bounded (FR-011, A4).** All of it gets :data:`WARM_UP_BOUND_SECONDS`. A step still running at
the bound is abandoned, logged as timed out, and left to first use. The blocking steps (a build,
the mint, a boto3 call, an import) run on daemon threads. The loop stays responsive while they run,
and a hung one cannot hold the process's exit either.

**No caller (FR-009, INV-003).** Warm-up holds no principal, reads nothing from squoot_be, calls no
tool and generates nothing. The provider connection is opened with a request that costs no tokens
and carries no content: the model list (``GET /models``) on the OpenAI-compatible surfaces, and
``ListAsyncInvokes`` on bedrock-runtime. A refusal (401, 403, 404) still comes back over the
connection, and the connection is all warm-up needs: it stays in the pool.

**Recorded (FR-024).** One line per step, per tier where a step is a tier's (``done``, ``failed``
with the exception's class, ``timed_out`` or ``not_applicable``), then one line with the total
duration.
"""

from __future__ import annotations

import asyncio
import contextvars
import importlib
import logging
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from concierge.config import ModelTier
from concierge.observability import tracing_enabled
from concierge.observability.connections import model_tier

__all__ = ["WARM_UP_BOUND_SECONDS", "StepOutcome", "warm_up"]

logger = logging.getLogger(__name__)

WARM_UP_BOUND_SECONDS = 10.0
"""The longest warm-up may hold startup (A4): long enough to open a TLS connection across regions
several times over, short enough that a hung provider keeps a new task out of service only briefly.
The agents service's health-check grace must cover it (``squoot_IaC``)."""

Outcome = Literal["done", "failed", "timed_out", "not_applicable"]


@dataclass(frozen=True)
class StepOutcome:
    """How one warm-up step ended. ``reason`` is the exception's class, for ``failed`` only."""

    step: Literal["model", "bearer", "connection", "tracing"]
    tier: str | None
    outcome: Outcome
    reason: str = ""


class _NotApplicable(Exception):  # noqa: N818 - an outcome, not an error
    """The step has nothing to do here: a deep tier with no model, no mantle, tracing off."""


async def warm_up(tools: list[Any], *, bound: float | None = None) -> list[StepOutcome]:
    """Warm the tiers, and the tracing code beside them, within ``bound`` (default
    :data:`WARM_UP_BOUND_SECONDS`). Never raises for a step: every outcome is returned and logged.

    ``tools`` is a catalog with the graph's tool names (``tools.build_tools``). The tool-bound model
    is kept per catalog (``brain/model.py::build_model``), so the one built here is the one every
    agent pass is handed.
    """
    started = time.monotonic()
    deadline = asyncio.get_running_loop().time() + (
        WARM_UP_BOUND_SECONDS if bound is None else bound
    )
    # Two tiers on one model share one client (EC-005). Their connection steps take turns on it,
    # so deep's request finds the connection fast's left in the pool instead of opening a second
    # one beside it. Tiers on different clients connect at once.
    turns: dict[int, asyncio.Lock] = {}
    groups = await asyncio.gather(
        _warm_tier(ModelTier.FAST, tools, deadline, turns),
        _warm_tier(ModelTier.DEEP, tools, deadline, turns),
        _warm_tracing(deadline),
    )
    outcomes = [outcome for group in groups for outcome in group]
    logger.info(
        "warm-up finished duration_ms=%d done=%d failed=%d timed_out=%d not_applicable=%d",
        round((time.monotonic() - started) * 1000),
        *(sum(o.outcome == kind for o in outcomes) for kind in _OUTCOMES),
    )
    return outcomes


_OUTCOMES: tuple[Outcome, ...] = ("done", "failed", "timed_out", "not_applicable")


async def _warm_tier(
    tier: ModelTier, tools: list[Any], deadline: float, turns: dict[int, asyncio.Lock]
) -> list[StepOutcome]:
    """Build ``tier``'s model, then mint its bearer and open its connection, in that order."""
    from concierge.brain import model as model_module

    base: list[Any] = []

    def build() -> None:
        # Looked up on the module at call time, as `build_graph` does, so a test that swaps the
        # builder swaps it here too.
        model_module.build_model(tier, tools)
        base.append(model_module.chat_model_for(tier))

    async def model() -> None:
        try:
            await _off_loop(build)
        except model_module.ModelConfigError:
            if tier is ModelTier.DEEP:
                # EC-004: no deep model is a supported configuration (the deep tier falls back to
                # fast), not a warm-up failure.
                raise _NotApplicable from None
            raise

    built = await _step("model", tier, deadline, model)
    if built.outcome != "done":
        dependent: Outcome = "timed_out" if built.outcome == "timed_out" else "not_applicable"
        return [
            built,
            _record(StepOutcome("bearer", tier.value, dependent)),
            _record(StepOutcome("connection", tier.value, dependent)),
        ]

    async def connection() -> None:
        async with turns.setdefault(id(base[0]), asyncio.Lock()):
            await _connect(base[0], tier)

    return [
        built,
        await _step("bearer", tier, deadline, lambda: _mint(base[0])),
        await _step("connection", tier, deadline, connection),
    ]


async def _mint(chat_model: Any) -> None:
    """Mint the mantle bearer off the loop; nothing to do on any other surface."""
    from concierge.brain.model import _BedrockBearerAuth

    auth = getattr(getattr(chat_model, "http_async_client", None), "auth", None)
    if not isinstance(auth, _BedrockBearerAuth):
        raise _NotApplicable
    await _off_loop(auth.token)


async def _connect(chat_model: Any, tier: ModelTier) -> None:
    """Open one connection to the provider serving ``tier``, through the client its turns use."""
    with model_tier(tier):
        openai_client = getattr(chat_model, "root_async_client", None)
        if openai_client is not None:
            import openai

            try:
                await openai_client.with_options(max_retries=0).models.list()
            except openai.APIStatusError:
                pass  # it answered, so the connection is open and back in the pool
            return
        runtime_client = getattr(chat_model, "client", None)
        if runtime_client is not None and hasattr(runtime_client, "list_async_invokes"):
            from botocore.exceptions import ClientError  # type: ignore[import-untyped]

            def list_async_invokes() -> None:
                try:
                    runtime_client.list_async_invokes(maxResults=1)
                except ClientError:
                    pass  # an answer all the same: the connection is in the pool

            await _off_loop(list_async_invokes)
            return
    raise _NotApplicable


async def _warm_tracing(deadline: float) -> list[StepOutcome]:
    async def load() -> None:
        if not tracing_enabled():
            raise _NotApplicable
        # The import `observability.callbacks()` makes on the first traced turn.
        await _off_loop(lambda: importlib.import_module("langfuse.langchain"))

    return [await _step("tracing", None, deadline, load)]


async def _step(
    name: Literal["model", "bearer", "connection", "tracing"],
    tier: ModelTier | None,
    deadline: float,
    work: Callable[[], Awaitable[None]],
) -> StepOutcome:
    """Run one step until ``deadline`` and record how it ended."""
    label = tier.value if tier is not None else None
    if asyncio.get_running_loop().time() >= deadline:
        return _record(StepOutcome(name, label, "timed_out"))
    try:
        async with asyncio.timeout_at(deadline):
            await work()
    except _NotApplicable:
        return _record(StepOutcome(name, label, "not_applicable"))
    except TimeoutError:
        return _record(StepOutcome(name, label, "timed_out"))
    except Exception as exc:
        return _record(StepOutcome(name, label, "failed", type(exc).__name__))
    return _record(StepOutcome(name, label, "done"))


def _record(outcome: StepOutcome) -> StepOutcome:
    # A failed or timed-out step is a warning, not an error: the process is fine and the step's
    # work happens on first use. Not applicable is not a problem at all (EC-004).
    logger.log(
        logging.WARNING if outcome.outcome in ("failed", "timed_out") else logging.INFO,
        "warm-up step=%s tier=%s outcome=%s reason=%s",
        outcome.step,
        outcome.tier or "-",
        outcome.outcome,
        outcome.reason or "-",
    )
    return outcome


async def _off_loop[T](fn: Callable[[], T]) -> T:
    """Run ``fn`` on a daemon thread, in this context, and await its result.

    Not ``asyncio.to_thread``: the default executor is joined when the loop closes, so a call that
    hangs (a provider that never answers a boto3 request) would hold the process's exit. A daemon
    thread abandoned at the bound holds nothing. Its result, when it comes, has nobody waiting.
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future[T] = loop.create_future()
    context = contextvars.copy_context()

    def settle(result: Any, error: BaseException | None) -> None:
        if future.done():
            return
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(result)

    def run() -> None:
        result: Any = None
        error: BaseException | None = None
        try:
            result = context.run(fn)
        except Exception as exc:
            error = exc
        try:
            loop.call_soon_threadsafe(settle, result, error)
        except RuntimeError:
            pass  # the loop has closed: nobody is waiting

    threading.Thread(target=run, name="concierge-warm-up", daemon=True).start()
    return await future
