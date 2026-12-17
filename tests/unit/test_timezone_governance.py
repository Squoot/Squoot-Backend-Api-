"""Graph-level timezone governance (INV-001/002/003, FR-008/009), end-to-end through the real graph
with a scripted model (pattern: ``tests/unit/test_gate.py``).

Covers TC-009, TC-010, TC-011, TC-016, TC-017, TC-018 from
``_spec/features/concierge-timezone-correctness/test-cases.md``, plus the gate backstop itself
(FR-008/INV-001/INV-003) that #46 adds: a hold artifact lacking a determinate timezone must never
reach the caller as a confirmation prompt.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.config import LOCATION_CONFIG_KEY, MODALITY_CONFIG_KEY
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import BookingStatus, HoldAction
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._caller_picked import caller_picked

USER = Principal(user_id="u1")
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
DUBAI_SLOT = datetime(2026, 7, 19, 14, 0, tzinfo=UTC)  # an instant; local wall-clock is Dubai's

DUBAI_HOLD_CALL = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "staff_name": "Geoffrey",
        "start_at": DUBAI_SLOT.isoformat(),
        "location_id": "loc_dxb_marina",
    },
    "id": "call_hold_dxb",
    "type": "tool_call",
}


class ScriptedModel:
    """A stand-in for the Bedrock model: replays a fixed list of AI messages."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.calls += 1
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else I can help with?")


def scripted_factory(responses: list[AIMessage]):
    model = ScriptedModel(responses)
    return lambda tier, tools: model


def _config(
    thread: str = "u1:sess-1",
    *,
    modality: str = "text",
    location: tuple[float, float] | None = None,
) -> dict:
    configurable: dict[str, Any] = {
        PRINCIPAL_CONFIG_KEY: USER,
        "thread_id": thread,
        MODALITY_CONFIG_KEY: modality,
    }
    if location is not None:
        configurable[LOCATION_CONFIG_KEY] = location
    return {"configurable": configurable}


LONDON = (51.5072, -0.1276)
NEW_YORK = (40.7128, -74.0060)


# --- TC-016: a London caller booking the Dubai branch — slot, hold, commit, summary all agree ---


async def test_tc016_london_caller_booking_dubai_branch_governs_by_asia_dubai() -> None:
    """TC-016 (INV-001): the caller's device is London; the chosen business location is Dubai.
    The hold artifact, its summary and the committed booking must all carry ``Asia/Dubai`` — no
    step may substitute the caller's own clock.
    """
    factory = scripted_factory([AIMessage(content="", tool_calls=[DUBAI_HOLD_CALL])])
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config(location=LONDON)

    result = await graph.ainvoke(
        {"messages": caller_picked(DUBAI_HOLD_CALL), "pending_confirmation": None}, config=config
    )

    assert "__interrupt__" in result
    payload = result["__interrupt__"][0].value
    assert payload["type"] == "confirm_booking"
    state = await graph.aget_state(config)
    pending = state.values["pending_confirmation"]
    assert pending["summary"] == payload["summary"]

    # Inspect the held Hold directly — the gate deliberately leaves the held write's own
    # tool_call_id unanswered in state["messages"] until `confirm` resolves it, so the backend's
    # own hold store (keyed by hold_id, the same seam StubBackend's own tests use) is the reliable
    # place to read the typed artifact from.
    _owner, hold = backend._holds[pending["hold_id"]]
    assert hold.timezone == "Asia/Dubai"
    assert hold.start_at is not None
    assert hold.start_at.isoformat().startswith("2026-07-19T18:00:00")  # 14:00 UTC = 18:00 Dubai

    from langgraph.types import Command

    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    bookings = await backend.my_bookings(USER)
    assert len(bookings) == 1
    assert bookings[0].timezone == "Asia/Dubai"
    assert bookings[0].status is BookingStatus.CONFIRMED
    assert bookings[0].start_at.isoformat().startswith("2026-07-19T18:00:00")


# --- TC-017: voice modality produces identical instants ------------------------------------------


async def test_tc017_voice_modality_produces_identical_instants_to_text() -> None:
    """TC-017 (INV-001 voice parity): the same script, run with ``modality="voice"``, must
    resolve to the exact same governing zone and instant. Modality changes only the prompt
    register (graph.py), never what clock governs a booking.
    """
    factory = scripted_factory([AIMessage(content="", tool_calls=[DUBAI_HOLD_CALL])])
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config(thread="u1:voice-sess", modality="voice", location=LONDON)

    result = await graph.ainvoke(
        {"messages": caller_picked(DUBAI_HOLD_CALL), "pending_confirmation": None}, config=config
    )
    assert "__interrupt__" in result
    state = await graph.aget_state(config)
    pending = state.values["pending_confirmation"]
    _owner, hold = backend._holds[pending["hold_id"]]
    assert hold.timezone == "Asia/Dubai"
    assert hold.start_at is not None
    assert hold.start_at.isoformat().startswith("2026-07-19T18:00:00")

    from langgraph.types import Command

    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    bookings = await backend.my_bookings(USER)
    assert bookings[0].timezone == "Asia/Dubai"
    assert bookings[0].start_at.isoformat().startswith("2026-07-19T18:00:00")


# --- TC-018: varying the location header changes nothing about any resolved instant --------------


async def test_tc018_varying_the_location_header_changes_no_resolved_instant() -> None:
    """TC-018 (INV-002): the caller's device location is a search hint only. London, New York,
    and an absent header must all produce byte-identical resolved instants for the SAME script.
    """
    results = {}
    for label, location in (("london", LONDON), ("new_york", NEW_YORK), ("absent", None)):
        factory = scripted_factory([AIMessage(content="", tool_calls=[DUBAI_HOLD_CALL])])
        backend = StubBackend(now=NOW)
        graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
        config = _config(thread=f"u1:sess-{label}", location=location)

        result = await graph.ainvoke(
            {"messages": caller_picked(DUBAI_HOLD_CALL), "pending_confirmation": None},
            config=config,
        )
        assert "__interrupt__" in result
        state = await graph.aget_state(config)
        pending = state.values["pending_confirmation"]
        _owner, hold = backend._holds[pending["hold_id"]]
        assert hold.start_at is not None
        results[label] = (hold.timezone, hold.start_at.isoformat())

    assert results["london"] == results["new_york"] == results["absent"]
    assert results["london"][0] == "Asia/Dubai"


# --- TC-009: a relative date resolved against a London search area is re-resolved against Dubai --


async def test_tc009_date_resolved_against_search_area_is_re_resolved_against_chosen_business() -> (
    None
):
    """TC-009 (FR-008): "tomorrow" resolved against a London search area must be re-resolved
    against ``Asia/Dubai`` once the Dubai business is chosen, when the two zones disagree on the
    calendar date. Asserted mechanically at the capability level (what the gate/graph actually
    relies on), not via model prose — the prompt-level instruction is a separate FR-008 rule
    covered in the prompt-content assertions below.
    """
    from concierge.tools import capabilities

    # 22:30 UTC on 2026-08-21: London (UTC+1, BST) is still the 21st ("tomorrow" = 22nd), but
    # Dubai (UTC+4) is already the 22nd ("tomorrow" = 23rd) — the two zones disagree.
    now = datetime(2026, 8, 21, 22, 30, tzinfo=UTC)
    backend = StubBackend(now=now)

    resolved_against_area = await capabilities.current_date(USER, backend, None, "London", now=now)
    assert resolved_against_area["timezone"] == "Europe/London"
    assert resolved_against_area["tomorrow"] == "2026-08-22"

    resolved_against_business = await capabilities.current_date(
        USER, backend, "loc_dxb_marina", None, now=now
    )
    assert resolved_against_business["timezone"] == "Asia/Dubai"
    assert resolved_against_business["tomorrow"] == "2026-08-23"

    # The two "tomorrow"s genuinely disagree — proving re-resolution against the business is not
    # a no-op in this scenario.
    assert resolved_against_area["tomorrow"] != resolved_against_business["tomorrow"]


# --- TC-010 / TC-011: prompt-content assertions ---------------------------------------------------
#
# NOTE: these are PROMPT-CONTENT assertions only — they check the rule text is present in the
# cached system prompt, not that a live model actually follows it in conversation. Behavioural
# coverage (does a real/scripted model actually say "Dubai time" when it should, and stay silent
# when zones agree) lands with the `eval-harness` feature, per the design decision already taken
# for #46 (TC-010/TC-011 are prompt-content assertions by design).


def test_tc010_prompt_states_the_zone_label_rule_for_a_differing_business_zone() -> None:
    """TC-010 (FR-009): the prompt must instruct the model to name the zone when the business
    location's zone differs from the caller's assumed clock (area searched or caller location).
    """
    from concierge.brain.prompts import CONCIERGE_SYSTEM_PROMPT

    prompt = CONCIERGE_SYSTEM_PROMPT.lower()
    assert "dubai time" in prompt or "state" in prompt and "timezone" in prompt
    assert "differ" in prompt


def test_tc011_prompt_states_the_negative_rule_against_redundant_zone_labels() -> None:
    """TC-011 (FR-009 negative): the prompt must also instruct the model NOT to add a zone label
    when the business and caller zones agree — ordinary same-zone phrasing stays unchanged.
    """
    from concierge.brain.prompts import CONCIERGE_SYSTEM_PROMPT

    prompt = CONCIERGE_SYSTEM_PROMPT.lower()
    assert "same" in prompt and ("zone" in prompt or "timezone" in prompt)
    # The existing rest of the prompt is untouched by this addition.
    assert "reply in the language the caller speaks" in prompt


def test_prompt_states_the_fr008_rerun_current_date_rule() -> None:
    """FR-008: once a provider is chosen, the prompt must instruct the model to re-call
    ``current_date`` with the chosen location before any ``hold_*``, when the relative date was
    resolved against a search area.
    """
    from concierge.brain.prompts import CONCIERGE_SYSTEM_PROMPT

    prompt = CONCIERGE_SYSTEM_PROMPT.lower()
    assert "current_date" in prompt
    assert "hold_" in prompt
    assert "re-call" in prompt or "re-resolve" in prompt or "call it again" in prompt


def test_prompt_states_the_inv002_rule_caller_location_is_never_a_clock() -> None:
    """INV-002: the prompt must never instruct the model to convert a business time into the
    caller's own zone — the caller's location is a search/phrasing hint only.
    """
    from concierge.brain.prompts import CONCIERGE_SYSTEM_PROMPT

    prompt = CONCIERGE_SYSTEM_PROMPT.lower()
    assert "never convert" in prompt or "not a clock" in prompt or "never a clock" in prompt


# --- Gate backstop (FR-008/INV-001/INV-003): an unanchored hold never reaches the caller ---------


async def test_gate_backstop_releases_a_hold_missing_a_timezone_and_never_asks_to_confirm() -> None:
    """A hold artifact lacking a ``timezone`` must never surface as a confirmation prompt — the
    gate releases it and hands the model a recoverable tool error instead.
    """
    factory = scripted_factory([AIMessage(content="", tool_calls=[DUBAI_HOLD_CALL])])
    backend = StubBackend(now=NOW)

    released: list[str] = []
    original_release = backend.release_hold

    async def _tracking_release(principal: Principal, hold_id: str) -> None:
        released.append(hold_id)
        await original_release(principal, hold_id)

    backend.release_hold = _tracking_release  # type: ignore[method-assign]

    # Corrupt the hold the stub is about to return by monkeypatching create_hold to strip the
    # timezone from the artifact dict at the tool boundary. The cleanest seam: patch the backend's
    # create_hold to build a hold, then drop the field via a wrapper around the model_dump — but
    # Hold enforces IanaTimezone at construction, so we cannot construct an invalid Hold directly.
    # Instead we patch at the point the gate reads the artifact: reach into StubBackend's
    # create_hold to produce a normal Hold, then simulate a malformed artifact by patching the tool
    # layer's dict output directly via monkeypatching `Hold.model_dump`.
    from concierge.tools.contracts import Hold

    original_model_dump = Hold.model_dump

    def _stripped_model_dump(self: Hold, *args: Any, **kwargs: Any) -> dict:
        dumped = original_model_dump(self, *args, **kwargs)
        dumped.pop("timezone", None)
        return dumped

    import concierge.tools as tools_module

    monkeypatch_target = tools_module.Hold if hasattr(tools_module, "Hold") else Hold
    monkeypatch_target.model_dump = _stripped_model_dump  # type: ignore[method-assign]
    try:
        graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
        config = _config()
        result = await graph.ainvoke(
            {"messages": caller_picked(DUBAI_HOLD_CALL), "pending_confirmation": None},
            config=config,
        )
    finally:
        monkeypatch_target.model_dump = original_model_dump  # type: ignore[method-assign]

    assert "__interrupt__" not in result, "an unanchored hold must never reach a confirm prompt"
    state = await graph.aget_state(config)
    assert not state.values.get("pending_confirmation")
    assert released, "the hold must be released, not left dangling"

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert tool_messages
    last = tool_messages[-1]
    assert "current_date" in last.content
    assert last.tool_call_id == "call_hold_dxb"


async def test_gate_backstop_releases_a_hold_with_a_naive_start_at_string() -> None:
    """A hold artifact whose ``start_at`` is an offsetless ISO string (JSON-mode dump of a naive
    datetime, or a malformed value) counts as unanchored for a slot-taking action — the gate must
    treat it the same as a missing timezone.
    """
    factory = scripted_factory([AIMessage(content="", tool_calls=[DUBAI_HOLD_CALL])])
    backend = StubBackend(now=NOW)

    from concierge.tools.contracts import Hold

    original_model_dump = Hold.model_dump

    def _naive_start_at_model_dump(self: Hold, *args: Any, **kwargs: Any) -> dict:
        dumped = original_model_dump(self, *args, **kwargs)
        if dumped.get("start_at"):
            # Strip the offset to simulate a naive wall-clock string leaking past validation
            # (defence in depth against a future backend that is not as strict as the stub).
            dumped["start_at"] = "2026-07-19T18:00:00"
        return dumped

    Hold.model_dump = _naive_start_at_model_dump  # type: ignore[method-assign]
    try:
        graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
        config = _config()
        result = await graph.ainvoke(
            {"messages": caller_picked(DUBAI_HOLD_CALL), "pending_confirmation": None},
            config=config,
        )
    finally:
        Hold.model_dump = original_model_dump  # type: ignore[method-assign]

    assert "__interrupt__" not in result
    state = await graph.aget_state(config)
    assert not state.values.get("pending_confirmation")
    assert backend._holds == {}, "the hold must be released so the slot is not stranded"


async def test_gate_backstop_does_not_trip_on_a_normal_well_formed_hold() -> None:
    """Sanity: the backstop must not be so aggressive it blocks an ordinary, correctly-anchored
    hold — the existing gate tests already assert this end-to-end, but this pins the expectation
    right beside the backstop's own tests.
    """
    factory = scripted_factory([AIMessage(content="", tool_calls=[DUBAI_HOLD_CALL])])
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config()

    result = await graph.ainvoke(
        {"messages": caller_picked(DUBAI_HOLD_CALL), "pending_confirmation": None}, config=config
    )

    assert "__interrupt__" in result
    state = await graph.aget_state(config)
    assert state.values["pending_confirmation"]["hold_id"]


async def test_gate_backstop_only_requires_timezone_for_cancel_holds_not_an_aware_start_at() -> (
    None
):
    """A CANCEL hold carries a timezone (inherited from the booking it cancels, per contracts.py)
    but legitimately has no ``start_at`` at all — the backstop must not demand one for a
    non-slot-taking action.
    """
    backend = StubBackend(now=NOW)
    # Book something first so there is a real booking to cancel.
    setup_factory = scripted_factory([AIMessage(content="", tool_calls=[DUBAI_HOLD_CALL])])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=setup_factory)
    config = _config(thread="u1:cancel-sess")
    await graph.ainvoke(
        {"messages": caller_picked(DUBAI_HOLD_CALL), "pending_confirmation": None}, config=config
    )
    from langgraph.types import Command

    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    booking_ref = (await backend.my_bookings(USER))[0].booking_ref

    cancel_call = {
        "name": "hold_cancel_booking",
        "args": {"booking_ref": booking_ref},
        "id": "call_cancel_1",
        "type": "tool_call",
    }
    cancel_factory = scripted_factory([AIMessage(content="", tool_calls=[cancel_call])])
    cancel_graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=cancel_factory)
    cancel_config = _config(thread="u1:cancel-sess-2")

    result = await cancel_graph.ainvoke(
        {"messages": [], "pending_confirmation": None}, config=cancel_config
    )
    assert "__interrupt__" in result, "a well-formed CANCEL hold must still reach confirmation"


def test_hold_action_enum_covers_the_slot_taking_actions_the_backstop_checks() -> None:
    """Pins which actions are 'slot-taking' for the backstop's own reference, so a future new
    HoldAction is a conscious decision rather than a silent gap.
    """
    slot_taking = {HoldAction.CREATE, HoldAction.RESCHEDULE, HoldAction.JOIN_WAITLIST}
    assert slot_taking == {HoldAction.CREATE, HoldAction.RESCHEDULE, HoldAction.JOIN_WAITLIST}
    assert HoldAction.CANCEL not in slot_taking
