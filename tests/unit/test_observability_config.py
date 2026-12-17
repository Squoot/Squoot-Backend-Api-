"""The Langfuse settings must bind to the SDK's OWN env names, not the ``CONCIERGE_`` prefix.

Why this test exists: every other setting on ``Settings`` is read with an ``env_prefix`` of
``CONCIERGE_``, so the Langfuse trio looks like it should follow suit — and it did, once. The
keys a user copies out of the Langfuse project settings page are named ``LANGFUSE_PUBLIC_KEY`` /
``LANGFUSE_SECRET_KEY`` / ``LANGFUSE_BASE_URL``, so a prefixed field silently read *nothing* from
a correctly-populated ``.env.local``: ``configure_tracing()`` returned ``False``, the service ran
untraced, and NOTHING failed — no exception, no warning louder than one INFO line. That is the
worst shape of bug for an observability system, because the symptom is the absence of data.

These tests pin the aliases so a future "tidy-up" back to the prefix has to break a test first.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from langfuse.types import (
    MaskOtelSpansParams,
    MaskOtelSpansResult,
    OtelSpanData,
    OtelSpanIdentifier,
)

from concierge.config import Settings
from concierge.observability.masking import REDACTED_MARKER, build_mask_otel_spans_hook


def test_langfuse_keys_are_read_from_the_sdk_native_env_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``LANGFUSE_*`` (no ``CONCIERGE_`` prefix) is what populates the Langfuse settings."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://us.cloud.langfuse.com")

    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.langfuse_public_key == "pk-lf-test"
    assert settings.langfuse_secret_key == "sk-lf-test"
    assert settings.langfuse_host == "https://us.cloud.langfuse.com"


def test_concierge_prefixed_spelling_also_still_binds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BOTH spellings work — the SDK-native alias is additive, not a replacement.

    ``populate_by_name=True`` (needed so ``Settings(langfuse_public_key=...)`` keeps working)
    also leaves the ``CONCIERGE_``-prefixed env name bound. That is deliberate and load-bearing:
    ``docs/DEPLOYMENT.md`` provisions these through Secrets Manager under the ``CONCIERGE_``
    names, so breaking that spelling would break the deployed path to fix the local one.

    The cost is that one secret has two spellings. The alias wins when both are set — pinned
    below so the precedence is a tested fact rather than a pydantic implementation detail.
    """
    monkeypatch.setenv("CONCIERGE_LANGFUSE_PUBLIC_KEY", "pk-lf-prefixed")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)

    assert Settings(_env_file=None).langfuse_public_key == "pk-lf-prefixed"  # type: ignore[call-arg]

    # When both are set, the SDK-native alias takes precedence.
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-alias")

    assert Settings(_env_file=None).langfuse_public_key == "pk-lf-alias"  # type: ignore[call-arg]


def test_langfuse_host_defaults_to_the_eu_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset host = the EU default. A US project MUST set LANGFUSE_BASE_URL explicitly."""
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)

    assert Settings(_env_file=None).langfuse_host == "https://cloud.langfuse.com"  # type: ignore[call-arg]


def test_settings_still_constructible_by_python_field_name() -> None:
    """``populate_by_name`` keeps field-name construction working alongside the aliases.

    Existing tests and callers build ``Settings(langfuse_public_key=...)`` directly; adding an
    alias without ``populate_by_name`` would have made that a validation error.
    """
    settings = Settings(_env_file=None, langfuse_public_key="pk-lf-byname")  # type: ignore[call-arg]

    assert settings.langfuse_public_key == "pk-lf-byname"


# ---------------------------------------------------------------------------------------------
# #79 — configure_tracing() constructs a client (rather than only promoting env vars), so
# mask_otel_spans has somewhere to attach.
# ---------------------------------------------------------------------------------------------


def test_configure_tracing_stays_a_no_op_when_keys_are_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Must-not-regress: dev/CI and any un-keyed deploy run untraced rather than failing."""
    import concierge.observability as observability
    from concierge.config import get_settings

    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("CONCIERGE_LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("CONCIERGE_LANGFUSE_SECRET_KEY", raising=False)
    get_settings.cache_clear()
    monkeypatch.setattr(observability, "_client", None)

    assert observability.configure_tracing() is False
    assert observability.tracing_enabled() is False
    assert observability.callbacks() == []
    assert observability.trace_metadata(user_id="u", session_id="s") == {}
    observability.flush()  # must not raise with no client

    get_settings.cache_clear()


def test_configure_tracing_constructs_a_client_with_the_mask_hook_when_keyed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#79: keys present -> a ``Langfuse`` client is constructed (not just env vars promoted),
    and it receives a ``mask_otel_spans`` callable built from ``trace_masking_enabled``.

    ``Langfuse`` itself is mocked so this test performs no network I/O and needs no real
    credentials — only that ``configure_tracing()`` actually calls the constructor with the
    right keyword.
    """
    import concierge.observability as observability
    from concierge.config import get_settings

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://us.cloud.langfuse.com")
    get_settings.cache_clear()
    monkeypatch.setattr(observability, "_client", None)

    fake_client = MagicMock(name="Langfuse instance")
    with patch("langfuse.Langfuse", return_value=fake_client) as mock_langfuse:
        assert observability.configure_tracing() is True
        assert observability.tracing_enabled() is True

        assert mock_langfuse.call_count == 1
        _, kwargs = mock_langfuse.call_args
        assert kwargs["public_key"] == "pk-test"
        assert kwargs["secret_key"] == "sk-test"
        assert kwargs["base_url"] == "https://us.cloud.langfuse.com"
        assert callable(kwargs["mask_otel_spans"])

        observability.flush()
        fake_client.flush.assert_called_once()

    monkeypatch.setattr(observability, "_client", None)
    get_settings.cache_clear()


def test_callbacks_returns_one_handler_without_raising_when_tracing_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: ``callbacks()`` must not raise on the configured path.

    An earlier draft read ``_client._public_key`` to pass into ``CallbackHandler(public_key=...)``
    — but ``Langfuse`` exposes neither ``_public_key`` nor ``public_key`` as an attribute, so that
    raised ``AttributeError`` the moment tracing was actually enabled. A test that only exercises
    the keys-unset path (where ``callbacks()`` returns ``[]`` before touching ``_client`` at all)
    can never catch this, which is exactly how this class of bug ships green.

    Uses a REAL ``Langfuse`` client (fake creds, unreachable ``base_url``) rather than a mock,
    because ``CallbackHandler()`` resolves itself via the SDK's own ``get_client()`` singleton
    registry (``LangfuseResourceManager._instances``) — a ``MagicMock`` standing in for the client
    would never populate that registry, so ``CallbackHandler()`` wouldn't find it. Construction and
    ``CallbackHandler()`` both do no network I/O; only export would.
    """
    import concierge.observability as observability

    client = Langfuse(
        public_key="pk-test-callbacks",
        secret_key="sk-test-callbacks",
        base_url="http://localhost:1",
    )
    monkeypatch.setattr(observability, "_client", client)
    try:
        handlers = observability.callbacks()

        assert len(handlers) == 1
        assert isinstance(handlers[0], CallbackHandler)
    finally:
        client.shutdown()
        monkeypatch.setattr(observability, "_client", None)


# ---------------------------------------------------------------------------------------------
# #79/#80 — the mask_otel_spans hook (concierge-pii-egress-controls FR-001/002/003/006/007,
# INV-002). These tests call the hook directly with constructed ``MaskOtelSpansParams`` — no
# network, no real Langfuse credentials, no client construction required.
# ---------------------------------------------------------------------------------------------

_TRACE_ID = "a" * 32
_SPAN_ID = "b" * 16
_IDENTIFIER = OtelSpanIdentifier(trace_id=_TRACE_ID, span_id=_SPAN_ID)

_CALLER_UTTERANCE = "My name is Priya Shah and my phone number is 555-0142."
_MODEL_OUTPUT = "Sure, Priya — I've got your number as 555-0142."


def _turn_span(
    *,
    attributes: dict[str, object] | None = None,
    instrumentation_scope_name: str | None = "langchain",
) -> OtelSpanData:
    """A span shaped like the ones LangChain's ``CallbackHandler`` actually emits for a turn."""
    return OtelSpanData(
        trace_id=_TRACE_ID,
        span_id=_SPAN_ID,
        parent_span_id=None,
        name="ChatBedrock",
        instrumentation_scope_name=instrumentation_scope_name,
        instrumentation_scope_version="1.0",
        attributes=attributes
        if attributes is not None
        else {
            "langfuse.trace.input": _CALLER_UTTERANCE,
            "langfuse.trace.output": _MODEL_OUTPUT,
            "langfuse.observation.input": _CALLER_UTTERANCE,
            "langfuse.observation.output": _MODEL_OUTPUT,
            "gen_ai.tool.name": "create_hold",
            "gen_ai.request.model": "claude-sonnet-5",
            "langfuse.observation.latency_ms": 842,
            "langfuse.observation.usage_details": {"input": 120, "output": 34},
            "langfuse.observation.cost_details": {"total": 0.0021},
            "user.id": "u-1",
            "session.id": "s-1",
        },
        resource_attributes={},
    )


def _params(*spans: OtelSpanData) -> MaskOtelSpansParams:
    return MaskOtelSpansParams(
        spans={
            OtelSpanIdentifier(trace_id=span.trace_id, span_id=span.span_id): span for span in spans
        }
    )


def test_masking_off_returns_no_hook() -> None:
    """FR-005: masking disabled means the hook is never installed at all."""
    assert build_mask_otel_spans_hook(masking_enabled=False) is None


def test_tc001_masking_active_strips_the_original_text() -> None:
    """TC-001: with masking active, neither the caller utterance nor the model output survives."""
    hook = build_mask_otel_spans_hook(masking_enabled=True)
    assert hook is not None

    result = hook(params=_params(_turn_span()))

    assert isinstance(result, MaskOtelSpansResult)
    patch = result.span_patches[_IDENTIFIER]
    assert patch is not None
    for key in (
        "langfuse.trace.input",
        "langfuse.trace.output",
        "langfuse.observation.input",
        "langfuse.observation.output",
    ):
        masked_value = patch.set_attributes[key]
        assert _CALLER_UTTERANCE not in str(masked_value)
        assert _MODEL_OUTPUT not in str(masked_value)
        assert "Priya" not in str(masked_value)
        assert "555-0142" not in str(masked_value)


def test_tc002_masking_disabled_is_a_positive_control_original_text_survives() -> None:
    """TC-002 (load-bearing positive control): with masking off, no hook runs at all, so the
    original text is exactly what would be exported — proving TC-001 exercises a live path
    rather than one that would pass even if masking silently did nothing.
    """
    hook = build_mask_otel_spans_hook(masking_enabled=False)
    assert hook is None

    span = _turn_span()
    assert span.attributes["langfuse.trace.input"] == _CALLER_UTTERANCE
    assert span.attributes["langfuse.trace.output"] == _MODEL_OUTPUT
    assert span.attributes["langfuse.observation.input"] == _CALLER_UTTERANCE
    assert span.attributes["langfuse.observation.output"] == _MODEL_OUTPUT


def test_tc003_masked_value_is_a_constant_non_empty_marker() -> None:
    """TC-003/FR-002: the masked value is non-empty and non-absent, distinguishing "masked" from
    "never captured" (A2). Deletion would fail this — the key must still be present.
    """
    hook = build_mask_otel_spans_hook(masking_enabled=True)
    assert hook is not None

    result = hook(params=_params(_turn_span()))
    patch = result.span_patches[_IDENTIFIER]
    assert patch is not None

    for key in (
        "langfuse.trace.input",
        "langfuse.trace.output",
        "langfuse.observation.input",
        "langfuse.observation.output",
    ):
        assert key in patch.set_attributes
        value = patch.set_attributes[key]
        assert value == REDACTED_MARKER
        assert value != ""
        assert value is not None
    # No delete_attributes: masking must not delete the keys (A2 — masked vs never-captured).
    assert patch.delete_attributes == ()


def test_tc004_and_tc016_structural_data_survives_masking_unmodified() -> None:
    """TC-004/TC-016/FR-003/INV-002: tool name, latency, token counts, cost, and session/user ids
    are untouched by the patch — the hook never even reads or mentions those keys.
    """
    hook = build_mask_otel_spans_hook(masking_enabled=True)
    assert hook is not None

    span = _turn_span()
    result = hook(params=_params(span))
    patch = result.span_patches[_IDENTIFIER]
    assert patch is not None

    structural_keys = (
        "gen_ai.tool.name",
        "gen_ai.request.model",
        "langfuse.observation.latency_ms",
        "langfuse.observation.usage_details",
        "langfuse.observation.cost_details",
        "user.id",
        "session.id",
    )
    for key in structural_keys:
        # Not patched at all — the original, unmasked value is what gets exported.
        assert key not in patch.set_attributes
        assert key not in patch.delete_attributes
        # And the source span itself (what the SDK would export absent a patch) is unchanged.
        assert span.attributes[key] == _turn_span().attributes[key]


def test_tc007_langchain_instrumented_span_is_still_masked() -> None:
    """TC-007/FR-006: a span from third-party (LangChain) instrumentation is masked exactly like
    any other — there is no scope filter that would let it slip through unmasked.
    """
    hook = build_mask_otel_spans_hook(masking_enabled=True)
    assert hook is not None

    span = _turn_span(instrumentation_scope_name="langchain")
    assert span.instrumentation_scope_name == "langchain"

    result = hook(params=_params(span))
    patch = result.span_patches[_IDENTIFIER]
    assert patch is not None
    assert patch.set_attributes["langfuse.trace.input"] == REDACTED_MARKER


class _RaisingAttributes(dict[str, object]):
    """A malformed span's ``.attributes`` mapping: any access raises instead of returning data."""

    def __contains__(self, key: object) -> bool:
        raise RuntimeError("span attributes unavailable")

    def __getitem__(self, key: str) -> object:
        raise RuntimeError("span attributes unavailable")


def test_tc008_hook_raises_on_a_malformed_span_instead_of_exporting_unmasked() -> None:
    """TC-008/FR-007: a malformed span makes the hook raise. It must NOT catch the error and fall
    back to returning None (which means "export this batch unchanged", i.e. unmasked) or to a
    result that omits a patch for the bad span while still shipping its raw attributes — either
    of those would leak unmasked text. Langfuse drops the whole batch when the hook raises, which
    is the fail-closed behaviour FR-007 requires.
    """
    hook = build_mask_otel_spans_hook(masking_enabled=True)
    assert hook is not None

    malformed_span = _turn_span(attributes=_RaisingAttributes())

    with pytest.raises(RuntimeError, match="span attributes unavailable"):
        hook(params=_params(malformed_span))


def test_span_with_no_text_attributes_gets_no_patch() -> None:
    """A span that never carried conversational text (e.g. a pure tool-timing span) is left
    entirely unpatched rather than acquiring spurious redaction-marker attributes. Per the SDK
    contract, omitting a span from ``span_patches`` (rather than mapping it to ``None``) is what
    "no change" looks like.
    """
    hook = build_mask_otel_spans_hook(masking_enabled=True)
    assert hook is not None

    span = _turn_span(attributes={"gen_ai.tool.name": "create_hold", "user.id": "u-1"})
    result = hook(params=_params(span))

    assert _IDENTIFIER not in result.span_patches


def test_client_construction_uses_mask_otel_spans_not_mask() -> None:
    """Pin FR-006's failure mode: ``mask=`` only applies to Langfuse-SDK-authored data and would
    silently never fire for our LangChain-emitted spans. A future "tidy-up" that renames this to
    ``mask=`` must break this test before it can ship.
    """
    import inspect

    from concierge.observability import configure_tracing

    source = inspect.getsource(configure_tracing)
    assert "mask_otel_spans=" in source
    assert "mask=" not in source


# --- error text and metadata also carry free text ---------------------------------------------


def test_an_error_message_quoting_the_caller_is_masked() -> None:
    """``status_message`` carries ``str(error)``, which routinely quotes the rejected input.

    LangChain's ``CallbackHandler`` sets it from ``on_tool_error``/``on_llm_error``/
    ``on_chain_error`` (``langfuse/_client/attributes.py`` OBSERVATION_STATUS_MESSAGE). A Pydantic
    ``ValidationError`` from ``tools/contracts.py`` echoes the offending value back, so a failing
    turn shipped the caller's words to Langfuse Cloud unredacted while the very same words were
    masked on ``observation.input``. FR-001 says conversational free text MUST be replaced; an
    error quoting the caller is exactly that.
    """
    span = _turn_span(
        attributes={
            "langfuse.observation.status_message": (
                f"ValidationError: staff_name must be a known stylist, got {_CALLER_UTTERANCE!r}"
            ),
            "langfuse.observation.level": "ERROR",
            "gen_ai.tool.name": "create_hold",
        }
    )
    hook = build_mask_otel_spans_hook(masking_enabled=True)
    assert hook is not None
    result = hook(params=_params(span))
    patched = result.span_patches[_IDENTIFIER].set_attributes

    assert patched["langfuse.observation.status_message"] == REDACTED_MARKER
    assert (
        "level" not in str(patched.keys()) or patched.get("langfuse.observation.level") is None
    ), "the severity label is not free text and must survive"


def test_metadata_subkeys_are_masked() -> None:
    """Metadata is flattened into DOTTED sub-keys, which an exact-match tuple can never reach.

    ``attributes.py`` writes ``langfuse.observation.metadata.<key>`` per entry, and the LangChain
    handler forwards the caller's whole metadata dict. An exact-match membership test against four
    fixed keys structurally cannot match those, so anything a future graph invocation puts in
    ``metadata=`` would egress verbatim with no test failing.
    """
    span = _turn_span(
        attributes={
            "langfuse.observation.metadata.user_note": _CALLER_UTTERANCE,
            "langfuse.trace.metadata.summary": _MODEL_OUTPUT,
            "langfuse.observation.metadata.langgraph_node": "agent",
        }
    )
    hook = build_mask_otel_spans_hook(masking_enabled=True)
    assert hook is not None
    result = hook(params=_params(span))
    patched = result.span_patches[_IDENTIFIER].set_attributes

    assert patched["langfuse.observation.metadata.user_note"] == REDACTED_MARKER
    assert patched["langfuse.trace.metadata.summary"] == REDACTED_MARKER


def test_operational_attributes_still_survive_the_widened_matcher() -> None:
    """Widening the matcher must not start redacting telemetry (FR-003).

    The whole value of the trace is that latency, tokens, cost, tool names and the session/user
    correlation stay readable. A prefix rule that caught ``langfuse.observation.usage_details``
    would make the AI-Ops view useless.
    """
    span = _turn_span()
    hook = build_mask_otel_spans_hook(masking_enabled=True)
    assert hook is not None
    result = hook(params=_params(span))
    patched = result.span_patches[_IDENTIFIER].set_attributes

    for survivor in (
        "gen_ai.tool.name",
        "gen_ai.request.model",
        "langfuse.observation.latency_ms",
        "langfuse.observation.usage_details",
        "langfuse.observation.cost_details",
        "user.id",
        "session.id",
    ):
        assert survivor not in patched, f"{survivor} must not be redacted"


def test_a_span_with_no_text_keys_still_fails_closed_when_its_attributes_are_broken() -> None:
    """Fail-closed must not depend on a matching key being present.

    Regression from widening the matcher: iterating ``attributes.items()`` and inferring "nothing
    to mask" skips a span whose element access is broken — and Langfuse then exports it with its
    raw attributes intact. A mapping can implement ``items()`` while ``in``/``[]`` raise, so the
    hook probes the mapping before concluding a span is clean.
    """
    hook = build_mask_otel_spans_hook(masking_enabled=True)
    assert hook is not None

    class _ItemsWorksButLookupRaises(dict[str, object]):
        def __contains__(self, key: object) -> bool:
            raise RuntimeError("span attributes unavailable")

        def __getitem__(self, key: str) -> object:
            raise RuntimeError("span attributes unavailable")

        def items(self):  # noqa: ANN201 - mirrors a mapping whose iteration still succeeds
            return [("gen_ai.tool.name", "create_hold")]

    with pytest.raises(RuntimeError, match="span attributes unavailable"):
        hook(params=_params(_turn_span(attributes=_ItemsWorksButLookupRaises())))


# --- against the SDK's OWN attribute builder, not a hand-written key list ----------------------


def test_the_hook_masks_the_keys_the_sdk_itself_produces() -> None:
    """FR-006 against real key names, not ones we typed into a fixture.

    Every other test here builds an ``OtelSpanData`` from a dict WE wrote, so they prove the hook
    handles the span we *think* Langfuse emits. That assumption is what hid the two gaps this test
    exists to close — ``status_message``, and the ``metadata`` family the SDK flattens into DOTTED
    sub-keys that an exact-match tuple can never reach.

    So the attributes here come from ``create_generation_attributes`` — the SDK's own builder, the
    one its LangChain ``CallbackHandler`` calls — rather than from a literal. If Langfuse renames a
    key or changes how metadata is flattened, this fails instead of silently masking nothing.

    Verified against a real ``CallbackHandler`` while writing it: a live handler emits
    ``langfuse.observation.input``/``output`` plus ``langfuse.observation.metadata.*``
    (``ls_provider``, ``ls_model_type``, ``lc_versions``, ...), which is the shape asserted below.
    A real handler is not driven here because ``CallbackHandler()`` resolves through a
    process-global client registry that refuses to trace when several clients exist, making it
    order-dependent inside the full suite.
    """
    from langfuse._client.attributes import create_generation_attributes

    attributes = create_generation_attributes(
        name="ChatBedrock",
        input=_CALLER_UTTERANCE,
        output=_MODEL_OUTPUT,
        status_message=f"ValidationError: unknown stylist in {_CALLER_UTTERANCE!r}",
        level="ERROR",
        metadata={"caller_note": _CALLER_UTTERANCE, "ls_provider": "bedrock"},
        model="claude-sonnet-5",
        usage_details={"input": 120, "output": 34},
        cost_details={"total": 0.0021},
    )
    attributes = {k: v for k, v in attributes.items() if v is not None}

    # The builder must actually have produced the shapes this test is about, or it proves nothing.
    assert "langfuse.observation.status_message" in attributes
    assert any(k.startswith("langfuse.observation.metadata.") for k in attributes), (
        f"expected flattened metadata sub-keys, got {sorted(attributes)}"
    )

    hook = build_mask_otel_spans_hook(masking_enabled=True)
    assert hook is not None
    result = hook(params=_params(_turn_span(attributes=attributes)))
    patched = result.span_patches[_IDENTIFIER].set_attributes

    for key, value in attributes.items():
        if key.startswith("langfuse.observation.metadata.") or key in (
            "langfuse.observation.input",
            "langfuse.observation.output",
            "langfuse.observation.status_message",
        ):
            assert patched.get(key) == REDACTED_MARKER, (
                f"the SDK emitted {key!r} carrying {value!r} and it was not redacted"
            )

    # Telemetry must survive: this is what makes the trace worth exporting at all (FR-003).
    for survivor in (
        "langfuse.observation.usage_details",
        "langfuse.observation.cost_details",
        "langfuse.observation.level",
    ):
        if survivor in attributes:
            assert survivor not in patched, f"{survivor} must not be redacted"
