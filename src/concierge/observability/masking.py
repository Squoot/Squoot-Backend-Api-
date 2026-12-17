"""The ``mask_otel_spans`` export-stage hook (``concierge-pii-egress-controls`` FR-001/002/003/006/007).

Redacts conversational free text — the caller's utterances and the model's generated output — from
Langfuse trace spans immediately before they leave the process, without touching anything else a
span carries (tool names, call order/nesting, latency, token counts, cost, session/user ids).

Deliberately built on ``mask_otel_spans``, never ``mask=``: our spans are produced by the LangChain
``CallbackHandler``, third-party OpenTelemetry instrumentation that Langfuse's ``mask=`` parameter
never sees (it only intercepts data set through Langfuse's own SDK APIs). Passing this hook to
``mask=`` instead would be silently accepted and would never fire — see
``docs/adr`` / issue #80 for the failure mode this module exists to close.
"""

from __future__ import annotations

import re

from langfuse.types import (
    MaskOtelSpansFunction,
    MaskOtelSpansParams,
    MaskOtelSpansResult,
    OtelSpanIdentifier,
    OtelSpanPatch,
)

from concierge.observability.conversation_log import FLOW_VALUE

# FR-002/A2: a constant, non-empty marker. Must be non-empty so a masked attribute is
# distinguishable from one that was never captured (absent) — deleting the attribute instead would
# make a silently-broken hook indistinguishable from correct operation.
REDACTED_MARKER = "[REDACTED]"

# FR-001/FR-006: the keys that carry conversational free text (langfuse/_client/attributes.py).
# Everything else on a span — tool name, timing, token/cost usage, resource/session attributes —
# is left untouched by construction: we never patch a key that is not matched here (FR-003).
_TEXT_ATTRIBUTES = (
    "langfuse.trace.input",
    "langfuse.trace.output",
    "langfuse.observation.input",
    "langfuse.observation.output",
    # ``str(error)`` from on_tool_error / on_llm_error / on_chain_error. A ValidationError out of
    # tools/contracts.py echoes the rejected value, so a failing turn shipped the caller's own
    # words here while the identical text was masked on ``observation.input``.
    "langfuse.observation.status_message",
)

# Metadata is flattened by the SDK into DOTTED sub-keys — ``langfuse.observation.metadata.<key>``,
# one per entry — so an exact-match membership test can never reach it however many keys are
# listed above. The LangChain handler forwards the caller's whole metadata dict (minus the
# ``langfuse_*`` control keys), which today is LangGraph's own node/thread bookkeeping; anything a
# future invocation puts in ``metadata=`` would egress verbatim. Matched by prefix so the hole is
# closed structurally rather than one key at a time.
_TEXT_ATTRIBUTE_PREFIXES = (
    "langfuse.trace.metadata.",
    "langfuse.observation.metadata.",
)


_ENUM = re.compile(r"[a-z][a-z0-9_]{0,63}")

# The metadata entries that leave unmasked: the correlation ids the brain stamps on a turn's trace
# (``trace_metadata``) and the fields of its ``hold_outcome`` event (``trace_hold_outcome``) — ids
# and enums, never words. An entry passes only under its exact key, directly below one of the two
# metadata prefixes, as a string of the shape listed; any other value under the same key — a
# sentence, a name with a space, a nested sub-key — is redacted like the rest of the metadata.
_PASSED_METADATA: dict[str, re.Pattern[str]] = {
    "call_id": FLOW_VALUE,
    "turn_id": FLOW_VALUE,
    "hold_id": FLOW_VALUE,
    "status": re.compile(r"committed|released|refused|outcome_unknown"),
    "booking_status": _ENUM,
    "release_ok": re.compile(r"true|false"),
    "reason": re.compile(r"expired|disabled|refused|error"),
    "code": _ENUM,
}


def _passes_unmasked(key: str, value: object) -> bool:
    """Whether a metadata attribute is one of the id/enum entries above, in its listed shape."""
    for prefix in _TEXT_ATTRIBUTE_PREFIXES:
        if key.startswith(prefix):
            shape = _PASSED_METADATA.get(key[len(prefix) :])
            return shape is not None and isinstance(value, str) and bool(shape.fullmatch(value))
    return False


def _carries_free_text(key: str) -> bool:
    """Whether a span attribute may contain conversational free text.

    Exact match for the fixed keys, prefix match for the flattened metadata families. Deliberately
    narrow: the sibling ``langfuse.observation.usage_details`` / ``cost_details`` /``latency_ms``
    and every ``gen_ai.*`` key are what make the trace worth keeping, so a broader
    ``langfuse.observation.`` rule would redact the telemetry along with the text (FR-003).
    """
    return key in _TEXT_ATTRIBUTES or key.startswith(_TEXT_ATTRIBUTE_PREFIXES)


def _mask_span_attributes(*, params: MaskOtelSpansParams) -> MaskOtelSpansResult | None:
    """Replace every free-text attribute with ``REDACTED_MARKER`` on each span that has one.

    Runs for every span in the export batch, regardless of which instrumentation produced it
    (FR-006/TC-007) — there is no scope filter here, so LangChain-emitted spans are masked exactly
    like any other. A span with no free-text key is simply omitted from ``span_patches``,
    which the SDK treats as "no change" for that span without affecting the rest of the batch.

    Deliberately NOT wrapped in a blanket ``try/except`` (FR-007): if reading ``span.attributes``
    or building a patch raises for some span, that exception is allowed to propagate out of this
    function. Per the SDK contract, a hook that raises causes Langfuse to drop the *entire* export
    batch rather than send it — losing the trace, which is the acceptable failure mode here, versus
    swallowing the error and returning a result (or ``None``, meaning "export unchanged") that would
    ship unmasked conversational text. Only "no text keys present" is a legitimate reason to skip a
    span; any error while inspecting a span must fail the whole batch, not fall back to unmasked.
    That is why the mapping is probed before a span is judged clean — see the note at the probe.
    """
    patches: dict[OtelSpanIdentifier, OtelSpanPatch | None] = {}
    for identifier, span in params.spans.items():
        attributes = span.attributes
        # Probe the mapping the same way the fixed-key implementation did, BEFORE deciding this
        # span has nothing to mask. A span whose attribute access is broken must make the hook
        # raise (FR-007/TC-008) so Langfuse drops the entire batch rather than exporting it: a
        # mapping can implement ``items()`` while ``in``/``[]`` raise, and inferring "no text here"
        # from a failed read is precisely how unmasked text would ship. This probe touches a key
        # that always carries free text when present, so a healthy span pays one lookup.
        _ = "langfuse.observation.input" in attributes
        present = {
            key: value
            for key in list(attributes)
            if _carries_free_text(key) and not _passes_unmasked(key, value := attributes[key])
        }
        if not present:
            continue
        patches[identifier] = OtelSpanPatch(
            set_attributes={key: REDACTED_MARKER for key in present}
        )
    return MaskOtelSpansResult(span_patches=patches)


def build_mask_otel_spans_hook(
    masking_enabled: bool,
) -> MaskOtelSpansFunction | None:
    """Return the ``mask_otel_spans`` hook to pass to ``Langfuse(...)``, or ``None`` to disable it.

    Gated on ``settings.trace_masking_enabled`` (FR-004/FR-005/INV-003 default masked; a single
    deliberate opt-out disables it). Returning ``None`` here — the "masking off" path — is
    distinct from the hook itself ever returning ``None``: this function decides once, at client
    construction, whether the hook is installed at all; the hook, once installed, never chooses to
    pass data through unmasked (see ``_mask_span_attributes``).
    """
    if not masking_enabled:
        return None
    return _mask_span_attributes
