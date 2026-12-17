"""Graph-level behaviour of the write path against the stub (concierge-real-booking-writes).

Real graph, scripted model, and a spy over ``StubBackend`` that counts what the brain asked the
backend to do. Assertions are COUNTS: LangGraph replays nodes on resume, and an absence proven only
by final state may simply never have been reached — each "never proposed" row has a positive
control that does propose.

W-1: TC-032, TC-033, TC-037 (FR-032, FR-033, FR-037).
W-2: TC-103, TC-104, and a reschedule that must not clash with itself (FR-035, FR-062, FR-063).
W-5: TC-016, TC-018, TC-020, TC-022, TC-023, TC-025, TC-026, TC-063, TC-064, TC-065, TC-070,
TC-079, TC-080, TC-089 (confirm outcomes: release quietly, per-action outcome lines).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import build_graph
from concierge.config import LOCATION_CONFIG_KEY, MODALITY_CONFIG_KEY
from concierge.tools import capabilities
from concierge.tools.backend import BackendError, CommitOutcomeUnknown, StubBackend
from concierge.tools.conflicts import ScheduleCheckFailed
from concierge.tools.contracts import Booking, BookingStatus, ScheduleCheck
from concierge.tools.handles import conversation_id_of, get_handle_store
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from concierge.tools.refusals import refusal

from ._caller_picked import caller_picked

USER = Principal(user_id="u1")
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 20, 15, 0, tzinfo=UTC)


class SpyBackend(StubBackend):
    """A stub that records every call the write path makes, in order."""

    def __init__(
        self,
        *,
        fail_check: bool = False,
        check_raises: Exception | None = None,
        hold_runs_longer_by: timedelta | None = None,
        confirm_raises: Exception | None = None,
        release_raises: Exception | None = None,
    ) -> None:
        super().__init__(now=NOW)
        self.calls: list[str] = []
        self.fail_check = fail_check
        self.check_raises = check_raises
        # What the commit / release raise (after being counted), to drive the refusal paths.
        self.confirm_raises = confirm_raises
        self.release_raises = release_raises
        # Simulates the assigned staff member's effective duration outlasting the catalogue's.
        self.hold_runs_longer_by = hold_runs_longer_by

    def count(self, name: str) -> int:
        return self.calls.count(name)

    async def check_schedule(self, *args: Any, **kwargs: Any) -> ScheduleCheck:
        self.calls.append("check_schedule")
        if self.fail_check:
            # What the real client raises when the schedule READ itself fails.
            raise ScheduleCheckFailed("schedule read failed at biz_salon_1")
        if self.check_raises is not None:
            raise self.check_raises
        return await super().check_schedule(*args, **kwargs)

    async def create_hold(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append("create_hold")
        hold = await super().create_hold(*args, **kwargs)
        if self.hold_runs_longer_by is not None and hold.end_at is not None:
            hold = hold.model_copy(update={"end_at": hold.end_at + self.hold_runs_longer_by})
        return hold

    async def confirm_hold(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append("confirm_hold")
        if self.confirm_raises is not None:
            raise self.confirm_raises
        return await super().confirm_hold(*args, **kwargs)

    async def release_hold(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append("release_hold")
        if self.release_raises is not None:
            raise self.release_raises
        await super().release_hold(*args, **kwargs)

    def seed_booking(self, start: datetime, status: BookingStatus, ref: str = "SQ_7001") -> None:
        """One of the caller's own bookings (no owner entry means the caller's)."""
        self._committed[f"seed:{ref}"] = Booking(
            booking_ref=ref,
            business_id="biz_salon_1",
            business_name="Sharp and Co. Barbers",
            location_id="loc_bne_valley",
            timezone="Australia/Brisbane",
            service="Men's Haircut",
            staff_name="Marcus",
            start_at=start,
            end_at=start + timedelta(minutes=45),
            status=status,
        )


class ScriptedModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.calls += 1
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else I can help with?")


SEARCH_CALL = {
    "name": "search_providers",
    "args": {"query": ""},
    "id": "call_search_1",
    "type": "tool_call",
}


def _config(thread: str, modality: str | None = None) -> dict:
    configurable: dict[str, Any] = {
        PRINCIPAL_CONFIG_KEY: USER,
        "thread_id": thread,
        LOCATION_CONFIG_KEY: (-27.4698, 153.0251),
    }
    if modality is not None:
        configurable[MODALITY_CONFIG_KEY] = modality
    return {"configurable": configurable}


def _hold_call(business_id: str, location_id: str) -> dict:
    return {
        "name": "hold_create_booking",
        "args": {
            "business_id": business_id,
            "service": "Men's Haircut",
            "staff_name": "Marcus",
            "start_at": SLOT.isoformat(),
            "location_id": location_id,
        },
        "id": "call_hold_1",
        "type": "tool_call",
    }


async def _propose_create(
    backend: SpyBackend, thread: str
) -> tuple[dict, dict, ScriptedModel, Any]:
    """Search, then ask for a create at SLOT. Returns (result, config, model, graph)."""
    model = ScriptedModel([AIMessage(content="", tool_calls=[SEARCH_CALL])])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    config = _config(thread)
    first = await graph.ainvoke({"messages": [], "pending_confirmation": None}, config=config)
    reply = next(m for m in first["messages"] if getattr(m, "tool_call_id", "") == "call_search_1")
    provider = json.loads(reply.content)[0]
    hold = _hold_call(provider["business_id"], provider["location_id"])
    model._responses.append(AIMessage(content="", tool_calls=[hold]))
    result = await graph.ainvoke(
        {"messages": caller_picked(hold), "pending_confirmation": None}, config=config
    )
    return result, config, model, graph


def _hold_reply(result: dict) -> str:
    message = next(
        m
        for m in result["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "call_hold_1"
    )
    return str(message.content)


async def test_tc032_the_schedule_is_checked_once_before_any_proposal() -> None:
    backend = SpyBackend()

    result, config, _model, graph = await _propose_create(backend, "u1:tc032")

    assert backend.count("check_schedule") == 1
    assert backend.count("create_hold") == 1
    assert backend.calls.index("check_schedule") < backend.calls.index("create_hold")
    # Positive control for TC-033: a free slot proposes and pauses for the caller's yes.
    assert "__interrupt__" in result
    state = await graph.aget_state(config)
    assert state.values["pending_confirmation"] is not None


async def test_tc033_a_clash_with_an_active_booking_requests_no_proposal() -> None:
    backend = SpyBackend()
    backend.seed_booking(SLOT - timedelta(minutes=15), BookingStatus.CONFIRMED)

    result, config, _model, graph = await _propose_create(backend, "u1:tc033")

    assert backend.count("check_schedule") == 1
    assert backend.count("create_hold") == 0
    assert "__interrupt__" not in result
    state = await graph.aget_state(config)
    assert state.values["pending_confirmation"] is None
    # The model is told why, in words with no identifier.
    reply = _hold_reply(result)
    assert "clashes" in reply
    assert "Men's Haircut" in reply
    assert "Sharp and Co. Barbers" in reply
    for identifier in ("SQ_7001", "biz_salon_1", "loc_bne_valley"):
        assert identifier not in reply


async def test_tc033_a_cancelled_booking_at_the_slot_does_not_block_the_proposal() -> None:
    backend = SpyBackend()
    backend.seed_booking(SLOT - timedelta(minutes=15), BookingStatus.CANCELLED)

    result, _config_, _model, _graph = await _propose_create(backend, "u1:tc033b")

    assert backend.count("create_hold") == 1
    assert "__interrupt__" in result


async def test_tc037_an_unreadable_schedule_proposes_nothing_and_says_so() -> None:
    backend = SpyBackend(fail_check=True)

    result, config, _model, graph = await _propose_create(backend, "u1:tc037")

    assert backend.count("check_schedule") == 1
    assert backend.count("create_hold") == 0
    assert "__interrupt__" not in result
    state = await graph.aget_state(config)
    assert state.values["pending_confirmation"] is None
    reply = _hold_reply(result)
    assert "could not be checked" in reply
    assert "nothing was proposed" in reply.lower()
    # The backend's own failure text never reaches the model.
    assert "schedule read failed" not in reply
    assert "biz_salon_1" not in reply


async def test_tc037_an_unexpected_exception_from_the_check_also_proposes_nothing_and_says_so() -> (
    None
):
    backend = SpyBackend(check_raises=RuntimeError("boom at biz_salon_1"))

    result, _config_, _model, _graph = await _propose_create(backend, "u1:tc037b")

    assert backend.count("check_schedule") == 1
    assert backend.count("create_hold") == 0
    assert "__interrupt__" not in result
    reply = _hold_reply(result)
    assert "could not be checked" in reply
    assert "boom" not in reply and "biz_salon_1" not in reply


async def test_fr006_a_refusal_about_the_request_reaches_the_model_and_proposes_nothing() -> None:
    """A two-location business with no location named: the stub's "which location" refusal is
    what the model must hear, not the FR-037 sentence."""
    backend = SpyBackend()

    with pytest.raises(BackendError) as raised:
        await capabilities.hold_create_booking(
            USER, backend, "biz_salon_1", "Men's Haircut", "Marcus", SLOT
        )

    assert "ask the caller which one" in str(raised.value)
    assert "could not be checked" not in str(raised.value)
    assert backend.count("check_schedule") == 1
    assert backend.count("create_hold") == 0
    # Positive control: naming the location proposes.
    await capabilities.hold_create_booking(
        USER, backend, "biz_salon_1", "Men's Haircut", "Marcus", SLOT, "loc_bne_valley"
    )
    assert backend.count("create_hold") == 1


# --- W-2 (#145): FR-062 / FR-063, the proposal's own span ------------------------------------


async def test_tc103_a_longer_proposal_with_a_free_extra_span_still_asks_for_the_yes() -> None:
    backend = SpyBackend(hold_runs_longer_by=timedelta(minutes=45))

    result, _config_, _model, _graph = await _propose_create(backend, "u1:tc103")

    # The extra span is judged against the day already read: still ONE schedule request (NFR-003).
    assert backend.count("check_schedule") == 1
    assert backend.count("create_hold") == 1
    assert backend.count("release_hold") == 0
    assert "__interrupt__" in result


async def test_tc104_a_longer_proposal_that_clashes_is_released_and_never_read_back() -> None:
    backend = SpyBackend(hold_runs_longer_by=timedelta(minutes=45))
    # The checked slot is 15:00-15:45; the proposal runs to 16:30 and swallows this 16:00 booking.
    backend.seed_booking(SLOT + timedelta(minutes=60), BookingStatus.CONFIRMED)

    result, config, _model, graph = await _propose_create(backend, "u1:tc104")

    assert backend.count("create_hold") == 1
    assert backend.count("release_hold") == 1
    assert "__interrupt__" not in result
    state = await graph.aget_state(config)
    assert state.values["pending_confirmation"] is None
    assert backend._holds == {}, "the released proposal must be gone from the backend"
    reply = _hold_reply(result)
    lowered = reply.lower()
    assert "clashes" in reply
    assert "another time" in lowered
    assert "move the existing booking" in lowered
    assert "cancel the existing booking" in lowered
    assert "Reserved, not yet booked" not in reply
    for identifier in ("SQ_7001", "biz_salon_1", "loc_bne_valley", "hold_"):
        assert identifier not in reply


async def test_tc104_a_failing_release_still_reports_the_clash() -> None:
    class FailingRelease(SpyBackend):
        async def release_hold(self, *args: Any, **kwargs: Any) -> None:
            self.calls.append("release_hold")
            raise BackendError("release blew up at biz_salon_1")

    backend = FailingRelease(hold_runs_longer_by=timedelta(minutes=45))
    backend.seed_booking(SLOT + timedelta(minutes=60), BookingStatus.CONFIRMED)

    result, _config_, _model, _graph = await _propose_create(backend, "u1:tc104b")

    assert backend.count("release_hold") == 1
    assert "__interrupt__" not in result
    reply = _hold_reply(result)
    assert "clashes" in reply
    assert "release blew up" not in reply


async def test_tc034_both_clash_refusals_name_the_month_and_another_years_year(
    pin_capability_clock: Callable[[datetime], None],
) -> None:
    # Before the proposal (FR-033) and after a longer one (FR-063), on the capability's clock.
    for clock, year_spoken in ((NOW, False), (NOW.replace(year=NOW.year - 1), True)):
        pin_capability_clock(clock)
        before = SpyBackend()
        before.seed_booking(SLOT - timedelta(minutes=15), BookingStatus.CONFIRMED)
        after = SpyBackend(hold_runs_longer_by=timedelta(minutes=45))
        after.seed_booking(SLOT + timedelta(minutes=60), BookingStatus.CONFIRMED)
        for backend, path in ((before, "before"), (after, "after")):
            result, *_ = await _propose_create(backend, f"u1:month-{path}-{clock.year}")

            reply = _hold_reply(result)
            assert "clashes" in reply and " of July" in reply, (path, reply)
            assert ("twenty twenty-six" in reply) is year_spoken, (path, reply)


# --- W-2 (#145): FR-035, a reschedule does not clash with the booking being moved ------------


async def _propose_reschedule(
    backend: SpyBackend, thread: str, new_start: datetime
) -> tuple[dict, dict, ScriptedModel, Any]:
    model = ScriptedModel(
        [AIMessage(content="", tool_calls=[{**MY_BOOKINGS_CALL}])],
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    config = _config(thread)
    first = await graph.ainvoke({"messages": [], "pending_confirmation": None}, config=config)
    reply = next(m for m in first["messages"] if getattr(m, "tool_call_id", "") == "call_list_1")
    rows = json.loads(reply.content)
    ref = next(r["booking_ref"] for r in rows if r["service"] == "Men's Haircut")
    hold = {
        "name": "hold_reschedule_booking",
        "args": {"booking_ref": ref, "new_start_at": new_start.isoformat()},
        "id": "call_hold_1",
        "type": "tool_call",
    }
    model._responses.append(AIMessage(content="", tool_calls=[hold]))
    result = await graph.ainvoke(
        {"messages": caller_picked(hold), "pending_confirmation": None}, config=config
    )
    return result, config, model, graph


MY_BOOKINGS_CALL = {"name": "my_bookings", "args": {}, "id": "call_list_1", "type": "tool_call"}


async def test_fr035_moving_a_booking_across_its_own_slot_proposes_and_asks() -> None:
    backend = SpyBackend()
    backend.seed_booking(SLOT, BookingStatus.CONFIRMED)

    result, _config_, _model, _graph = await _propose_reschedule(
        backend, "u1:fr035", SLOT + timedelta(minutes=15)
    )

    assert backend.count("check_schedule") == 1
    assert backend.count("create_hold") == 1
    assert "__interrupt__" in result


async def test_fr035_a_reschedule_onto_a_different_booking_is_still_refused() -> None:
    backend = SpyBackend()
    backend.seed_booking(SLOT, BookingStatus.CONFIRMED)
    backend.seed_booking(SLOT + timedelta(hours=3), BookingStatus.CONFIRMED, ref="SQ_7002")

    result, config, _model, graph = await _propose_reschedule(
        backend, "u1:fr035b", SLOT + timedelta(hours=3, minutes=10)
    )

    assert backend.count("check_schedule") == 1
    assert backend.count("create_hold") == 0
    assert "__interrupt__" not in result
    assert "clashes" in _hold_reply(result)
    state = await graph.aget_state(config)
    assert state.values["pending_confirmation"] is None


# --- W-5 (#148): confirm outcomes -------------------------------------------------------------

ACTIONS = ("create", "reschedule", "cancel", "join_waitlist")

# What the model is told, per action, when a commit was refused (FR-026).
OUTCOME_LINES = {
    "create": "Nothing was booked.",
    "reschedule": "Their original booking is unchanged.",
    "cancel": "The booking was not cancelled.",
    "join_waitlist": "They were not added to the waitlist.",
}

CALL_ID = "call_hold_1"


async def _propose(
    backend: SpyBackend,
    thread: str,
    action: str = "create",
    *,
    modality: str | None = None,
) -> tuple[dict, dict, Any]:
    """Read what the action needs, then propose it. Returns (result, config, graph)."""
    needs_booking = action in ("reschedule", "cancel")
    if needs_booking:
        backend.seed_booking(SLOT, BookingStatus.CONFIRMED)
    reads = [SEARCH_CALL, MY_BOOKINGS_CALL] if needs_booking else [SEARCH_CALL]
    model = ScriptedModel([AIMessage(content="", tool_calls=reads)])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    config = _config(thread, modality)
    first = await graph.ainvoke({"messages": [], "pending_confirmation": None}, config=config)
    by_id = {m.tool_call_id: m for m in first["messages"] if isinstance(m, ToolMessage)}
    provider = json.loads(by_id["call_search_1"].content)[0]
    business, location = provider["business_id"], provider["location_id"]
    ref = None
    if needs_booking:
        ref = next(
            r["booking_ref"]
            for r in json.loads(by_id["call_list_1"].content)
            if r["service"] == "Men's Haircut"
        )
    calls = {
        "create": ("hold_create_booking", _hold_call(business, location)["args"]),
        "reschedule": (
            "hold_reschedule_booking",
            {"booking_ref": ref, "new_start_at": (SLOT + timedelta(minutes=15)).isoformat()},
        ),
        "cancel": ("hold_cancel_booking", {"booking_ref": ref}),
        "join_waitlist": (
            "hold_join_waitlist",
            {
                "business_id": business,
                "service": "Men's Haircut",
                "preferred_from": SLOT.isoformat(),
                "preferred_until": (SLOT + timedelta(hours=2)).isoformat(),
                "location_id": location,
            },
        ),
    }
    name, args = calls[action]
    hold = {"name": name, "args": args, "id": CALL_ID, "type": "tool_call"}
    model._responses.append(AIMessage(content="", tool_calls=[hold]))
    result = await graph.ainvoke(
        {"messages": caller_picked(hold), "pending_confirmation": None}, config=config
    )
    assert "__interrupt__" in result, f"{action} was not proposed: {_hold_reply(result)}"
    return result, config, graph


YES = {"confirmed": True}
NO = {"confirmed": False}


async def _answer(graph: Any, config: dict, answer: Any) -> dict:
    return await graph.ainvoke(Command(resume=answer), config=config)


def _answers(result: dict) -> list[str]:
    """Every ToolMessage text answering the held call, in order."""
    return [
        str(m.content)
        for m in result["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == CALL_ID
    ]


async def _assert_answered_once_and_clear(graph: Any, config: dict, result: dict) -> str:
    answers = _answers(result)
    assert len(answers) == 1, f"held call answered {len(answers)} times: {answers}"
    state = await graph.aget_state(config)
    assert state.values["pending_confirmation"] is None
    assert not state.interrupts
    return answers[0]


async def test_tc016_a_held_proposal_commits_only_when_a_yes_resumes_it() -> None:
    backend = SpyBackend()
    _result, config, graph = await _propose(backend, "u1:tc016")

    assert backend.count("create_hold") == 1
    assert backend.count("confirm_hold") == 0
    state = await graph.aget_state(config)
    assert state.values["pending_confirmation"] is not None

    await _answer(graph, config, YES)  # positive control: the yes does commit
    assert backend.count("confirm_hold") == 1


async def test_tc018_a_no_releases_the_proposal_and_never_commits() -> None:
    backend = SpyBackend()
    _result, config, graph = await _propose(backend, "u1:tc018")

    result = await _answer(graph, config, NO)

    assert backend.count("release_hold") == 1
    assert backend.count("confirm_hold") == 0
    reply = await _assert_answered_once_and_clear(graph, config, result)
    assert "declined" in reply
    assert OUTCOME_LINES["create"] in reply


async def test_tc020_a_slot_taken_commit_says_nothing_was_booked_and_to_offer_times() -> None:
    backend = SpyBackend(confirm_raises=refusal("slot_taken"))
    _result, config, graph = await _propose(backend, "u1:tc020")

    result = await _answer(graph, config, YES)

    assert backend.count("confirm_hold") == 1
    assert backend.count("release_hold") == 1
    reply = await _assert_answered_once_and_clear(graph, config, result)
    assert OUTCOME_LINES["create"] in reply
    assert "get_availability" in reply
    assert "nearest times" in reply
    assert backend._holds == {}, "the released proposal must be gone from the backend"


async def test_tc022_an_unknown_outcome_does_not_release_the_proposal() -> None:
    backend = SpyBackend(confirm_raises=CommitOutcomeUnknown("unknown", code="x"))
    _result, config, graph = await _propose(backend, "u1:tc022")

    result = await _answer(graph, config, YES)

    assert backend.count("confirm_hold") == 1
    assert backend.count("release_hold") == 0
    assert len(backend._holds) == 1, "an unknown outcome leaves the proposal untouched"
    await _assert_answered_once_and_clear(graph, config, result)


async def test_tc023_an_unknown_outcome_sends_the_model_to_read_the_bookings_first() -> None:
    backend = SpyBackend(confirm_raises=CommitOutcomeUnknown("unknown", code="x"))
    _result, config, graph = await _propose(backend, "u1:tc023")

    result = await _answer(graph, config, YES)

    reply = await _assert_answered_once_and_clear(graph, config, result)
    assert "outcome is unknown" in reply
    assert "my_bookings" in reply
    assert "before saying anything" in reply
    # Never claims the opposite of what is unknown.
    for line in OUTCOME_LINES.values():
        assert line not in reply


@pytest.mark.parametrize(
    "raised",
    [
        refusal("slot_taken"),
        BackendError("that hold is stale", code="hold_stale"),
        refusal("hold_expired"),
        refusal("inside_cancellation_window"),
    ],
    ids=["slot_taken", "stale", "expired", "inside_window"],
)
async def test_tc025_a_refused_commit_releases_once(raised: BackendError) -> None:
    backend = SpyBackend(confirm_raises=raised)
    _result, config, graph = await _propose(backend, f"u1:tc025:{raised.code}")

    result = await _answer(graph, config, YES)

    assert backend.count("confirm_hold") == 1
    assert backend.count("release_hold") == 1
    await _assert_answered_once_and_clear(graph, config, result)


@pytest.mark.parametrize("action", ACTIONS)
async def test_tc026_a_refused_commit_reports_its_actions_outcome_line(action: str) -> None:
    backend = SpyBackend(confirm_raises=refusal("inside_cancellation_window"))
    _result, config, graph = await _propose(backend, f"u1:tc026:{action}", action)

    result = await _answer(graph, config, YES)

    reply = await _assert_answered_once_and_clear(graph, config, result)
    assert OUTCOME_LINES[action] in reply
    assert "too close to the time to change online" in reply
    for other, line in OUTCOME_LINES.items():
        if other != action:
            assert line not in reply


@pytest.mark.parametrize("modality", ["text", "voice"])
@pytest.mark.parametrize("action", ACTIONS)
async def test_tc063_no_yes_means_no_commit_in_either_modality(action: str, modality: str) -> None:
    backend = SpyBackend()
    _result, config, graph = await _propose(
        backend, f"u1:tc063:{action}:{modality}", action, modality=modality
    )

    assert backend.count("create_hold") == 1
    assert backend.count("confirm_hold") == 0
    state = await graph.aget_state(config)
    assert state.interrupts, "the proposal waits for the caller"

    await _answer(graph, config, YES)  # positive control: the same proposal commits on a yes
    assert backend.count("confirm_hold") == 1


async def test_tc064_an_unclear_answer_commits_nothing_and_keeps_one_interrupt_live() -> None:
    backend = SpyBackend()
    _result, config, graph = await _propose(backend, "u1:tc064")

    # The spec's literal wording. Four meaningful words with an affirmative lead, which the terse
    # rule read as YES until 2026-10-09: "but which shop" is not agreement, so it is UNCLEAR now.
    result = await _answer(graph, config, "yeah, but which shop?")

    assert backend.count("confirm_hold") == 0
    assert backend.count("release_hold") == 0
    assert "__interrupt__" in result
    state = await graph.aget_state(config)
    assert len(state.interrupts) == 1
    assert state.values["pending_confirmation"] is not None

    await _answer(graph, config, YES)  # positive control
    assert backend.count("confirm_hold") == 1


async def test_a_terse_yes_that_changes_course_commits_nothing_and_reaches_the_agent() -> None:
    """ "Yeah, Tuesday instead" committed the ORIGINAL hold (2026-10-09): the terse rule read only
    the lead. It commits nothing. It asks for another day, so the hold is released and the caller's
    words reach the agent as their turn (P7), rather than a re-ask that forgets Tuesday.
    """
    backend = SpyBackend()
    _result, config, model, graph = await _propose_create(backend, "u1:yes-but-change")
    calls_at_gate = model.calls

    result = await _answer(graph, config, "Yeah, Tuesday instead")

    assert backend.count("confirm_hold") == 0
    assert backend.count("release_hold") == 1
    assert await backend.my_bookings(USER) == []
    assert model.calls == calls_at_gate + 1, "the agent's turn on the caller's words, no side reply"
    said = [m.content for m in result["messages"] if isinstance(m, HumanMessage)]
    assert said[-1] == "Yeah, Tuesday instead"
    outcome = await _assert_answered_once_and_clear(graph, config, result)
    assert "released" in outcome and "Nothing was booked" in outcome


async def test_tc065_every_path_answers_the_held_call_exactly_once() -> None:
    paths: dict[str, tuple[SpyBackend, Any]] = {
        "commit": (SpyBackend(), YES),
        "refusal": (SpyBackend(confirm_raises=refusal("slot_taken")), YES),
        "unknown": (SpyBackend(confirm_raises=CommitOutcomeUnknown("u", code="x")), YES),
        "other_error": (SpyBackend(confirm_raises=BackendError("boom")), YES),
        "release_raises": (SpyBackend(release_raises=BackendError("no release")), NO),
        "release_raises_on_refusal": (
            SpyBackend(
                confirm_raises=refusal("slot_taken"), release_raises=BackendError("no release")
            ),
            YES,
        ),
    }
    for name, (backend, answer) in paths.items():
        _result, config, graph = await _propose(backend, f"u1:tc065:{name}")
        result = await _answer(graph, config, answer)
        await _assert_answered_once_and_clear(graph, config, result)

    # Expiry for real: the clock passes the proposal's expiry before the yes.
    backend = SpyBackend()
    _result, config, graph = await _propose(backend, "u1:tc065:expiry")
    backend._fixed_now = NOW + timedelta(days=1)
    result = await _answer(graph, config, YES)
    await _assert_answered_once_and_clear(graph, config, result)


async def test_tc070_a_yes_that_replays_the_node_makes_one_booking() -> None:
    backend = SpyBackend()
    _result, config, graph = await _propose(backend, "u1:tc070")

    # An unclear answer first: the yes then resumes a node that replays that earlier answer.
    await _answer(graph, config, "hmm, what was the price?")
    await _answer(graph, config, YES)

    assert backend.count("confirm_hold") == 1
    assert len(await backend.my_bookings(USER)) == 1


# #158 / FR-019 / TC-019: what the model is told after a successful commit. The reference is never
# spoken — it is in the app — so the text carries the speakable details and no identifier at all.
_HANDLE_RE = re.compile(r"h_[0-9a-f]+")


def _confirm_message(result: dict) -> ToolMessage:
    return next(
        m for m in result["messages"] if isinstance(m, ToolMessage) and m.name == "confirm_hold"
    )


_OUTCOME_OPENERS = {
    "create": "Booked and confirmed:",
    "reschedule": "Moved and confirmed:",
    "cancel": "Cancelled:",
    "join_waitlist": "Added to the waitlist:",
}
# The outcome word the caller must hear, and the instruction to say it, per action (#158).
_OUTCOME_TELL = {
    "create": ("booked", "Tell the caller it is booked, in the past tense"),
    "reschedule": ("moved", "Tell the caller it has been moved, in the past tense"),
    "cancel": ("cancelled", "Tell the caller it has been cancelled, in the past tense"),
    "join_waitlist": ("waitlist", "Tell the caller they are on the waitlist, in the past tense"),
}


@pytest.mark.parametrize("action", ACTIONS)
async def test_158_each_commit_line_states_its_outcome_and_tells_the_model_to_say_it(
    action: str,
) -> None:
    backend = SpyBackend()
    _result, config, graph = await _propose(backend, f"u1:158:{action}", action)

    result = await _answer(graph, config, YES)

    content = str(_confirm_message(result).content)
    word, instruction = _OUTCOME_TELL[action]
    assert word in content.lower()
    assert instruction in content
    assert "naming the service" in content
    assert content.endswith("never offer to; if they ask for it, say it is in the app.")


@pytest.mark.parametrize("action", ACTIONS)
async def test_tc019_a_commit_tells_the_model_the_details_and_that_the_reference_is_in_the_app(
    action: str,
) -> None:
    backend = SpyBackend()
    _result, config, graph = await _propose(backend, f"u1:tc019:{action}", action)

    result = await _answer(graph, config, YES)

    assert backend.count("confirm_hold") == 1  # a count: the node replays on resume
    message = _confirm_message(result)
    content = str(message.content)
    assert content.startswith(_OUTCOME_OPENERS[action])
    assert "reference is in the caller's app" in content
    assert not _HANDLE_RE.search(content), content
    real = message.artifact
    assert isinstance(real, dict)
    # The REAL record rides on the artifact (the app's card shows the reference) and is not in the text.
    for key in ("booking_ref", "rescheduled_from_ref", "waitlist_entry_id", "business_id"):
        if real.get(key):
            assert str(real[key]) not in content, key
    assert real.get("booking_ref") or real.get("waitlist_entry_id")
    assert "Men's Haircut" in content
    if action != "join_waitlist":
        assert "Marcus" in content
    # Spoken day and time in the location's zone (Brisbane, UTC+10): SLOT is 15:00Z, i.e. 1am.
    assert "Tuesday" in content or "Monday" in content


async def test_tc019_a_create_names_the_business_and_the_local_time_and_never_the_reference() -> (
    None
):
    backend = SpyBackend()
    _result, config, graph = await _propose(backend, "u1:tc019:detail")

    result = await _answer(graph, config, YES)

    message = _confirm_message(result)
    content = str(message.content)
    business = message.artifact["business_name"]
    assert business and f"at {business}" in content
    assert "Tuesday the twenty-first at one" in content  # 2026-07-20T15:00Z is 01:00 Brisbane
    assert message.artifact["booking_ref"] not in content


async def test_fr019_a_waitlist_confirmation_names_the_business_the_caller_confirmed() -> None:
    """A committed waitlist entry carries no business name; the held proposal the caller said yes
    to does, so the confirmation takes it from there."""
    backend = SpyBackend()
    _result, config, graph = await _propose(backend, "u1:fr019:wl", "join_waitlist")
    pending = (await graph.aget_state(config)).values["pending_confirmation"]
    business = pending["business_name"]
    assert business  # what the caller was asked about names the business

    result = await _answer(graph, config, YES)

    assert backend.count("confirm_hold") == 1
    message = _confirm_message(result)
    content = str(message.content)
    assert "business_name" not in message.artifact or not message.artifact["business_name"]
    assert f"at {business}" in content
    assert "on the waitlist" in content
    assert message.artifact["waitlist_entry_id"] not in content
    # Positive control: a create's record names the business itself, and the text has it once.
    _r2, config2, graph2 = await _propose(SpyBackend(), "u1:fr019:wl2")
    created = _confirm_message(await _answer(graph2, config2, YES))
    assert created.artifact["business_name"] in str(created.content)


async def test_tc019_positive_control_the_old_substituted_record_form_is_caught() -> None:
    backend = SpyBackend()
    _result, config, graph = await _propose(backend, "u1:tc019:control")
    result = await _answer(graph, config, YES)
    record = _confirm_message(result).artifact

    store = get_handle_store()
    substituted = await store.substitute(conversation_id_of(config), record)
    old_content = f"Done — committed: {json.dumps(substituted, default=str)}"

    assert _HANDLE_RE.search(old_content), old_content  # the detector catches the old form


async def test_tc079_an_expired_proposal_is_reported_as_lapsed() -> None:
    backend = SpyBackend()
    _result, config, graph = await _propose(backend, "u1:tc079")
    backend._fixed_now = NOW + timedelta(days=1)

    result = await _answer(graph, config, YES)

    reply = await _assert_answered_once_and_clear(graph, config, result)
    assert backend.count("confirm_hold") == 1
    assert "lapsed" in reply
    assert "propose it again" in reply
    assert OUTCOME_LINES["create"] in reply
    assert len(await backend.my_bookings(USER)) == 0


async def test_tc080_a_yes_said_twice_books_once() -> None:
    backend = SpyBackend()
    _result, config, graph = await _propose(backend, "u1:tc080")

    await _answer(graph, config, YES)
    try:
        await _answer(graph, config, YES)  # nothing is waiting: it may raise or do nothing
    except Exception:  # noqa: BLE001 - either is fine; the count is what matters
        pass

    assert backend.count("confirm_hold") == 1
    assert len(await backend.my_bookings(USER)) == 1


async def test_tc089_a_release_that_raises_on_decline_still_answers_once() -> None:
    backend = SpyBackend(release_raises=BackendError("release blew up at biz_salon_1"))
    _result, config, graph = await _propose(backend, "u1:tc089")

    result = await _answer(graph, config, NO)

    assert backend.count("release_hold") == 1
    assert backend.count("confirm_hold") == 0
    reply = await _assert_answered_once_and_clear(graph, config, result)
    assert OUTCOME_LINES["create"] in reply
    assert "release blew up" not in reply
    assert "biz_salon_1" not in reply


@pytest.mark.parametrize("modality", ["text", "voice"])
@pytest.mark.parametrize("said", ["Cancel it", "Yes, cancel it", "Go ahead and cancel it please"])
async def test_a_spoken_cancel_it_cancels_through_the_real_gate(said: str, modality: str) -> None:
    """The caller's own words, not a tap, answer "Shall I cancel…?" and the booking is cancelled
    — committed exactly once, with the hold never released."""
    backend = SpyBackend()
    _result, config, graph = await _propose(
        backend, f"u1:cancel-said:{said}:{modality}", "cancel", modality=modality
    )

    result = await _answer(graph, config, said)

    assert backend.count("confirm_hold") == 1
    assert backend.count("release_hold") == 0
    reply = await _assert_answered_once_and_clear(graph, config, result)
    assert reply.startswith("Cancelled:"), reply
    # Still ahead, so still upcoming, as cancelled: Go's upcoming window returns every status
    # (golden CR-08).
    assert [b.status for b in await backend.my_bookings(USER)] == [BookingStatus.CANCELLED]


@pytest.mark.parametrize("said", ["Don't cancel it", "No, keep it"])
async def test_a_spoken_keep_it_at_a_cancel_gate_releases_and_cancels_nothing(said: str) -> None:
    backend = SpyBackend()
    _result, config, graph = await _propose(backend, f"u1:cancel-kept:{said}", "cancel")

    result = await _answer(graph, config, said)

    assert backend.count("confirm_hold") == 0
    assert backend.count("release_hold") == 1
    reply = await _assert_answered_once_and_clear(graph, config, result)
    assert OUTCOME_LINES["cancel"] in reply
    assert [b.status for b in await backend.my_bookings(USER)] == [BookingStatus.CONFIRMED]


async def test_cancel_it_said_to_a_booking_proposal_still_declines_it() -> None:
    """The cancel gate's reading must not leak into "Shall I book…?": there "cancel it" drops it."""
    backend = SpyBackend()
    _result, config, graph = await _propose(backend, "u1:cancel-said-at-create", "create")

    result = await _answer(graph, config, "Cancel it")

    assert backend.count("confirm_hold") == 0
    assert backend.count("release_hold") == 1
    reply = await _assert_answered_once_and_clear(graph, config, result)
    assert OUTCOME_LINES["create"] in reply
