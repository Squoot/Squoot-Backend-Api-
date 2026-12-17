"""TC-015/INV-001 and TC-019/INV-005 — the two things this feature must NOT have changed.

This feature (`concierge-pii-egress-controls`) closes three PII egress paths, but two properties
must survive it exactly as they were:

- **INV-001** — masking never widens what the model can see. It is an export-stage hook
  (``concierge.observability.masking``) that never touches ``ConciergeState`` or a tool's schema, so
  the model-visible surface for a turn must be byte-for-byte what it was before this feature.
- **INV-005** — the FR-072 audit log of committed writes is a *compliance* control, not a privacy
  one, and A6 says explicitly that this feature must not trade one for the other: it stays intact
  and unredacted, with the acting identities, even while trace masking (a privacy control) is
  active for the very same turn. That pairing — both controls exercised in one run — is the point,
  so TC-019 drives a committed booking with masking ON rather than asserting the log line in
  isolation.
"""

from __future__ import annotations

import logging

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import build_graph
from concierge.tools import build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._caller_picked import caller_picked

USER = Principal(user_id="u1")

HOLD_CALL = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_2",
        "service": "Men's Haircut",
        "staff_name": "Geoffrey",
        "start_at": "2026-07-17T15:00:00+00:00",
    },
    "id": "call_hold_1",
    "type": "tool_call",
}


class ScriptedModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages, config=None, **kwargs):  # noqa: ANN001, ANN003, ANN201
        return self._responses.pop(0) if self._responses else AIMessage(content="ok")


# --- TC-015 / INV-001 ----------------------------------------------------------------------------
#
# Same approach as test_scaffold.py::test_principal_is_never_a_model_visible_argument: assert
# directly against the tool schema and state shape the model sees, rather than against masking
# behaviour — masking is an export-stage hook (concierge.observability.masking) that runs on spans
# already built from what the model already saw, so the only way it could widen the model-visible
# surface is by something upstream of export changing. This pins that nothing upstream did.


def test_tc015_tool_schema_carries_no_attribute_this_feature_added() -> None:
    """INV-001: the exact tool catalog and each tool's model-visible argument schema, unchanged.

    Mirrors ``test_graph_builds_with_expected_tools`` (the catalog) and
    ``test_principal_is_never_a_model_visible_argument`` (no identity in any schema) — both already
    pinned pre-feature invariants. Restated here as the feature's own regression: if masking, TTL,
    or log-hygiene work had reached into a tool signature, either assertion would catch it.
    """
    tools = build_tools(StubBackend())
    names = {t.name for t in tools}

    assert names == {
        "current_date",
        "where_am_i",
        "end_call",
        "show_last_options",
        "search_providers",
        "list_categories",
        "list_areas",
        "get_service_pricing",
        "get_opening_hours",
        "get_availability",
        "find_openings",
        "my_bookings",
        "my_calendar",
        "find_calendar_items",
        "add_calendar_item",
        "change_calendar_item",
        "mark_calendar_item_done",
        "remove_calendar_item",
        "check_schedule_conflicts",
        "hold_create_booking",
        "hold_reschedule_booking",
        "hold_cancel_booking",
        "hold_join_waitlist",
    }

    for tool in tools:
        assert "config" not in tool.args, f"{tool.name} exposes config to the model"
        assert "principal" not in tool.args, f"{tool.name} exposes principal to the model"
        assert "user_id" not in tool.args, f"{tool.name} takes identity as an argument"
        # Nothing this feature built — no masking flag, no TTL, no redaction marker — is a
        # tool argument. The schema's key set is exactly the tool's own intent args.
        for leaked in ("mask", "masking", "redact", "ttl", "expiry", "trace"):
            assert not any(leaked in arg.lower() for arg in tool.args), (
                f"{tool.name}.args unexpectedly mentions {leaked!r}: {sorted(tool.args)}"
            )


def test_tc015_conciergestate_carries_no_attribute_this_feature_added() -> None:
    """INV-001: ``ConciergeState`` — what actually lands in the model's context — is unchanged.

    ``concierge.observability.masking`` and the checkpointer TTL wiring both operate outside this
    TypedDict entirely (export-stage and Redis-key-lifetime respectively), so this feature has no
    legitimate reason to add a key here. Asserted against ``__annotations__`` directly so a stray
    new field fails this test even before any test exercises it.
    """
    from concierge.brain.state import ConciergeState

    assert set(ConciergeState.__annotations__) == {"messages", "pending_confirmation"}


# --- TC-019 / INV-005 -----------------------------------------------------------------------------


async def test_tc019_audit_log_survives_intact_with_masking_active_in_the_same_run(
    caplog,
) -> None:
    """TC-019/INV-005/SC-007/A6: with trace masking ACTIVE, a committed booking still produces the
    FR-072 audit line, unredacted, carrying the acting identities and the full booking record.

    Masking (``concierge.observability.masking``) only ever touches Langfuse span attributes on the
    trace *export* path — it has no reach into ``logging`` at all, so the two controls being
    asserted in the same run is what proves they are independent rather than merely coincidentally
    both green. ``trace_masking_enabled`` is read directly rather than wired through Langfuse
    client construction: this test needs no network/credentials, and the compile-time-independence
    argument above is exactly what makes that a faithful proxy for "masking active".
    """
    from concierge.config import Settings

    assert Settings(_env_file=None).trace_masking_enabled is True  # type: ignore[call-arg]

    thread_id = "u1:tc019-audit-with-masking"
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread_id}}
    backend = StubBackend()
    checkpointer = InMemorySaver()

    model = ScriptedModel([AIMessage(content="", tool_calls=[HOLD_CALL])])
    graph = build_graph(backend, checkpointer=checkpointer, model_factory=lambda t, tools: model)

    with caplog.at_level(logging.INFO, logger="concierge.brain.graph"):
        result = await graph.ainvoke(
            {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
        )
        assert "__interrupt__" in result, "expected the graph to pause at the confirmation gate"

        model2 = ScriptedModel([AIMessage(content="Booked!")])
        graph2 = build_graph(
            backend, checkpointer=checkpointer, model_factory=lambda t, tools: model2
        )
        resumed = await graph2.ainvoke(Command(resume={"confirmed": True}), config=config)
        assert "__interrupt__" not in resumed

    commit_lines = [r for r in caplog.records if r.getMessage().startswith("commit sub=")]
    assert len(commit_lines) == 1, "expected exactly one FR-072 audit line for the committed write"
    message = commit_lines[0].getMessage()

    # Acting identities, unredacted.
    assert f"sub={USER.user_id}" in message
    assert "act=concierge" in message
    # The booking record itself, intact — not replaced by a masking placeholder of any kind.
    assert "REDACTED" not in message
    assert "Geoffrey" in message
    assert "biz_salon_2" in message


async def test_the_audit_line_carries_booking_facts_but_not_the_callers_words(caplog) -> None:
    """FR-072/INV-005: the commit audit line must not become a back-door transcript.

    The line deliberately logs the full booking record at INFO, unmasked, so a commit is
    auditable independently of Langfuse. That is a considered exemption — but it is only
    defensible while the record holds BOOKING facts. If the caller's own utterances ever reached
    it, the exemption would quietly become the fourth log leak, in the one place explicitly
    licensed to print unredacted data.

    Verified against a live container before writing this: a booking made while the caller said
    "My name is Wilhelmina Zothique and my number is 0412 999 111" produced an audit line
    containing the booking ref, business, service and times — and neither the name nor the number.
    This pins that separation so a future record shape cannot erode it silently.
    """
    caller_words = "My name is Wilhelmina Zothique and my number is 0412 999 111"

    thread_id = "u1:audit-has-no-caller-text"
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread_id}}
    backend = StubBackend()
    checkpointer = InMemorySaver()

    model = ScriptedModel([AIMessage(content="", tool_calls=[HOLD_CALL])])
    graph = build_graph(backend, checkpointer=checkpointer, model_factory=lambda t, tools: model)

    with caplog.at_level(logging.INFO, logger="concierge.brain.graph"):
        await graph.ainvoke(
            {
                "messages": [("user", caller_words), *caller_picked(HOLD_CALL)],
                "pending_confirmation": None,
            },
            config=config,
        )
        model2 = ScriptedModel([AIMessage(content="Booked!")])
        graph2 = build_graph(
            backend, checkpointer=checkpointer, model_factory=lambda t, tools: model2
        )
        await graph2.ainvoke(Command(resume={"confirmed": True}), config=config)

    commit_lines = [r for r in caplog.records if r.getMessage().startswith("commit sub=")]
    assert len(commit_lines) == 1, "expected exactly one FR-072 audit line"
    message = commit_lines[0].getMessage()

    # The exemption's justification: booking facts, present and unredacted.
    assert "booking_ref" in message
    assert "REDACTED" not in message
    # Its limit: nothing the caller actually said.
    assert "Zothique" not in message, "the caller's name reached the audit line"
    assert "0412 999 111" not in message, "the caller's phone number reached the audit line"
    assert caller_words not in message
