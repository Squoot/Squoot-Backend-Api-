"""Observability — per-turn tracing to **Langfuse Cloud** (SaaS over NAT, ADR-0011).

Every turn is a trace: the call graph — which tools ran, in what order and nesting — plus latency
breakdown, tokens and cost (FR-070). Feeds the Admin AI-Ops view (backend component 4). Prompt
versioning + the eval harness graduate here at P4.

FR-070 as originally written also promised the transcript, model I/O and every tool ARGUMENT.
That is no longer true and must not be read as a guarantee: the PII masking below redacts exactly
those, and tool arguments travel on ``observation.input``/``output`` so they are masked with them.
This is the amendment the PII spec's assumption A5 records as owed — the trace answers "why did it
act that way" from the call graph and timings, not from the caller's exact words. The exact words
live in one place only, the conversation log (``observability/conversation_log.py``, FR-014), and
turning that on never unmasks a trace (FR-018).

Correlation (ADR-0011, FR-071): ``session_id == thread_id`` → Langfuse ``session_id``; one trace per
turn with child spans for graph/tools/LLM. **The metadata must be set on the OUTERMOST invocation** —
Langfuse does not back-fill it onto the parent trace, so setting it deeper loses the correlation.
A ``/v1/chat`` turn adds its call-flow ``call_id``/``turn_id`` to that metadata and names its trace
back on ``turn_end`` (:class:`TurnTrace`); a hold's settling is a ``hold_outcome`` event in the
trace that settled it (:func:`trace_hold_outcome`).

There is deliberately no self-hosted Langfuse and no in-VPC OTel collector (ADR-0011 corrected that
earlier plan): traces egress to Langfuse Cloud. ``configure_tracing`` stays a no-op until keys are
set, so dev/CI and any un-keyed deploy run untraced rather than failing.

PII egress (``concierge-pii-egress-controls`` spec, FR-001/002/003/006/007): conversational free
text — the caller's utterances and the model's generated output — is masked on the trace **export**
path before it leaves the process, via Langfuse's ``mask_otel_spans`` hook. This is deliberately
**not** the ``mask=`` parameter: ``mask`` only applies to data set through Langfuse's own SDK APIs
(``start_observation()``, ``update()``, ``set_trace_io()``), and every span here is produced by the
LangChain ``CallbackHandler`` — third-party OpenTelemetry instrumentation that ``mask`` never sees.
Passing a hook to ``mask=`` would be silently accepted and would never fire.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from concierge.config import get_settings
from concierge.observability.conversation_log import FLOW_VALUE
from concierge.observability.masking import build_mask_otel_spans_hook

if TYPE_CHECKING:
    from langchain_core.callbacks import BaseCallbackHandler
    from langfuse import Langfuse

logger = logging.getLogger(__name__)

_client: Langfuse | None = None


def configure_tracing() -> bool:
    """Construct the Langfuse client if configured; no-op otherwise. Returns whether tracing is on.

    Constructing the client explicitly (rather than only promoting env vars and letting the SDK
    discover them ambiently) is what gives ``mask_otel_spans`` somewhere to attach — see #79. The
    client is built exactly once per process; a second call is a no-op that returns the existing
    state, matching the previous idempotent behaviour.
    """
    global _client
    if _client is not None:
        return True

    settings = get_settings()

    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        logger.info("langfuse keys not set — running untraced")
        return False

    from langfuse import Langfuse

    _client = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        base_url=settings.langfuse_host,
        mask_otel_spans=build_mask_otel_spans_hook(settings.trace_masking_enabled),
    )
    logger.info(
        "langfuse tracing enabled (host=%s, masking=%s)",
        settings.langfuse_host,
        settings.trace_masking_enabled,
    )
    return True


def tracing_enabled() -> bool:
    return _client is not None


def callbacks() -> list[BaseCallbackHandler]:
    """The LangChain callbacks for a run — empty when tracing is off.

    ``CallbackHandler()`` resolves its client via ``get_client()``, which returns the single
    ``Langfuse`` instance constructed in ``configure_tracing()`` (the SDK keys its client registry
    by public key and returns the sole instance in a single-project setup — see
    ``LangfuseResourceManager``). So the ``mask_otel_spans`` hook attached there is guaranteed to be
    the one this handler's spans export through, with no client object passed here directly.
    """
    if _client is None:
        return []
    from langfuse.langchain import CallbackHandler

    return [CallbackHandler()]


def trace_metadata(
    *,
    user_id: str,
    session_id: str,
    modality: str = "text",
    call_id: str | None = None,
    turn_id: str | None = None,
) -> dict[str, Any]:
    """Langfuse trace attributes for the OUTERMOST invocation (FR-071).

    ``modality`` tags the turn text|voice so the same brain's traces stay comparable across the two
    clients — voice turns are otherwise indistinguishable from typed ones (INV-011).

    ``call_id`` and ``turn_id`` are the ids the turn's call-flow lines carry (``X-Call-Id`` /
    ``X-Turn-Id``, ``observability/call_flow.py``): plain trace metadata, so a CloudWatch turn and
    its Langfuse trace join on them. Each is stamped only when it is shaped like an id — the
    masking hook lets these two keys through for exactly that shape (``masking.py``).
    """
    if _client is None:
        return {}
    metadata: dict[str, Any] = {
        "langfuse_user_id": user_id,
        "langfuse_session_id": session_id,
        "langfuse_tags": [f"modality:{modality}"],
    }
    for key, value in (("call_id", call_id), ("turn_id", turn_id)):
        if value is not None and FLOW_VALUE.fullmatch(value):
            metadata[key] = value
    return metadata


# An OTel trace id, as Langfuse writes one.
_TRACE_ID = re.compile(r"[0-9a-f]{32}")


class TurnTrace:
    """One turn's tracing: the ids for its trace metadata (``trace_metadata``'s ``call_id`` and
    ``turn_id``) and the handlers it ran with, so the turn's terminal call-flow step can name the
    Langfuse trace it produced (``turn_end``'s ``trace_id``).

    Every Langfuse handler the turn is given comes from :meth:`callbacks`, which remembers it; the
    handler's own ``last_trace_id`` is the trace its latest root run opened. With tracing off there
    are no handlers, so :attr:`trace_id` is ``None`` and nothing new is logged.
    """

    __slots__ = ("_handlers", "call_id", "turn_id")

    def __init__(self, *, call_id: str | None = None, turn_id: str | None = None) -> None:
        self.call_id = call_id
        self.turn_id = turn_id
        self._handlers: list[Any] = []

    def callbacks(self) -> list[BaseCallbackHandler]:
        handlers = callbacks()
        self._handlers.extend(handlers)
        return handlers

    @property
    def trace_id(self) -> str | None:
        """The trace the turn's latest traced run opened, or ``None`` (untraced, or never ran)."""
        for handler in reversed(self._handlers):
            value = getattr(handler, "last_trace_id", None)
            if isinstance(value, str) and _TRACE_ID.fullmatch(value):
                return value
        return None


# The call-flow steps that settle a hold, and the ``status`` each is recorded under in the trace.
_HOLD_OUTCOMES = {
    "hold_committed": "committed",
    "hold_released": "released",
    "hold_commit_refused": "refused",
    "hold_outcome_unknown": "outcome_unknown",
}
# The fields each may carry into the trace, renamed so no key collides with LangGraph's own.
_HOLD_OUTCOME_FIELDS = {
    "hold_committed": (("status", "booking_status"),),
    "hold_released": (("ok", "release_ok"),),
    "hold_commit_refused": (("reason", "reason"), ("code", "code")),
    "hold_outcome_unknown": (),
}


def trace_hold_outcome(event: str, fields: Mapping[str, Any]) -> None:
    """Record how a hold settled in the trace that settled it: a ``hold_outcome`` event under the
    run that committed or released it, with ``hold_id`` and ``status`` (committed · released ·
    refused · outcome_unknown) and, by kind, ``booking_status``, ``release_ok`` or the refusal's
    ``reason`` class and ``code``.

    Called by :func:`~concierge.observability.call_flow.call_flow_event` for the four hold steps,
    so the trace and the call-flow line are written at the same moment from the same fields. Ids
    and enums only, every value a string; the masking hook lets these keys through for exactly that
    shape and redacts anything else. A no-op with tracing off, outside a traced run, or for any
    other step. Never raises: a turn must not fail for its trace.
    """
    status = _HOLD_OUTCOMES.get(event)
    if _client is None or status is None:
        return
    try:
        observation = _current_observation()
        if observation is None:
            return
        metadata = {"hold_id": str(fields.get("hold_id")), "status": status}
        for source, key in _HOLD_OUTCOME_FIELDS[event]:
            value = fields.get(source)
            if value is not None:
                metadata[key] = str(value).lower() if isinstance(value, bool) else str(value)
        observation.create_event(name="hold_outcome", metadata=metadata)
    except Exception:
        logger.warning("langfuse: could not record a %s outcome", event)


def _current_observation() -> Any | None:
    """The Langfuse observation of the LangChain run this code is executing inside, if any.

    A graph node runs with its child config in LangChain's context variable; its callback manager
    names the node's run and carries the turn's Langfuse handler, which keeps one observation per
    run it saw start. That mapping is the SDK's own (``CallbackHandler._runs``), not public API:
    ``tests/unit/test_trace_correlation.py`` drives it through the real handler, so an SDK upgrade
    that moves it fails there, and here it only means no ``hold_outcome`` event.
    """
    from langchain_core.runnables.config import var_child_runnable_config
    from langfuse.langchain import CallbackHandler

    config = var_child_runnable_config.get()
    manager = config.get("callbacks") if config else None
    run_id = getattr(manager, "parent_run_id", None)
    if run_id is None:
        return None
    for handler in getattr(manager, "handlers", None) or ():
        if isinstance(handler, CallbackHandler):
            runs = getattr(handler, "_runs", None)
            observation = runs.get(run_id) if isinstance(runs, dict) else None
            if observation is not None and hasattr(observation, "create_event"):
                return observation
    return None


def flush() -> None:
    """Flush pending spans — call on shutdown so a scaling-in task doesn't drop its traces."""
    if _client is None:
        return
    _client.flush()
