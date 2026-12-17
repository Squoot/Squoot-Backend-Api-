"""The confirm gate, end-to-end through the real graph with a scripted model (INV-005, FR-035…038).

No AWS: a scripted model factory emits the tool calls a real model would. That is the point — these
assert the GRAPH's behaviour, not the model's cooperation. A model that tries to book without asking
still cannot, because no tool commits and the only commit path is behind the interrupt.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import Confirmation, build_graph, classify_confirmation
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import BookingStatus
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._caller_picked import caller_picked

USER = Principal(user_id="u1")
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 17, 15, 0, tzinfo=UTC)

HOLD_CALL = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_1",
        # A service the stub's catalog actually lists. The backend refuses one a business does
        # not sell (see StubBackend._resolve_service), so a placeholder name would fail the hold
        # here for a reason that has nothing to do with what these tests are about.
        "service": "Men's Haircut",
        "staff_name": "Geoffrey",
        "start_at": SLOT.isoformat(),
        # biz_salon_1 spans two locations (Brisbane + Dubai); these tests are not about location
        # disambiguation, so pin the one they have always implicitly meant.
        "location_id": "loc_bne_valley",
    },
    "id": "call_hold_1",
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
    """A ``model_factory`` that replays ``responses`` instead of calling Bedrock."""
    model = ScriptedModel(responses)
    return lambda tier, tools: model


def _config(thread: str = "u1:sess-1") -> dict:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}


async def test_write_pauses_at_the_gate_and_commits_nothing() -> None:
    """A hold_* tool call suspends the run; no booking exists while it waits (INV-005)."""
    factory = scripted_factory([AIMessage(content="", tool_calls=[HOLD_CALL])])
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)

    result = await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=_config()
    )

    assert "__interrupt__" in result, "the graph must pause for confirmation"
    payload = result["__interrupt__"][0].value
    assert payload["type"] == "confirm_booking"
    assert "Geoffrey" in payload["summary"]
    assert await backend.my_bookings(USER) == [], "nothing may be booked before the user confirms"


async def test_yes_resumes_and_commits() -> None:
    """The user's explicit yes — and only that — produces the booking (FR-036/038)."""
    factory = scripted_factory([AIMessage(content="", tool_calls=[HOLD_CALL])])
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config()

    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)

    bookings = await backend.my_bookings(USER)
    assert len(bookings) == 1
    assert bookings[0].status is BookingStatus.CONFIRMED
    assert bookings[0].staff_name == "Geoffrey"


async def test_no_releases_the_hold_and_books_nothing() -> None:
    """Declining commits nothing and frees the slot rather than leaving it held."""
    factory = scripted_factory([AIMessage(content="", tool_calls=[HOLD_CALL])])
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config()

    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    await graph.ainvoke(Command(resume={"confirmed": False}), config=config)

    assert await backend.my_bookings(USER) == []
    assert backend._holds == {}, "a declined hold must be released, not left to expire"


async def test_unclear_answer_keeps_the_hold_and_the_interrupt_live() -> None:
    """An ambiguous reply is not a yes: nothing commits, the hold stays open (FR-065) — AND the
    interrupt stays live, so the client always has something to resume.

    Regression: unclear used to fall through to ``agent``, consuming the interrupt while the hold
    was still open. The next "yes" then had nothing to resume, stranding the hold until TTL expiry
    or double-proposing it. It must loop in place instead.
    """
    factory = scripted_factory([AIMessage(content="", tool_calls=[HOLD_CALL])])
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config()

    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    result = await graph.ainvoke(Command(resume="what time was that again?"), config=config)

    assert await backend.my_bookings(USER) == []
    assert len(backend._holds) == 1, "an unclear answer must not throw the hold away"
    assert "__interrupt__" in result, "the interrupt must stay live, not fall through to agent"

    state = await graph.aget_state(config)
    assert state.interrupts, "pending_confirmation must not go stale after an unclear answer"
    assert state.values["pending_confirmation"]["hold_id"]

    # A subsequent clear yes on the SAME live interrupt still resumes and commits.
    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    bookings = await backend.my_bookings(USER)
    assert len(bookings) == 1
    assert bookings[0].status is BookingStatus.CONFIRMED


async def test_yes_answers_the_holds_tool_call_id_exactly_once() -> None:
    """Regression: the held write's ToolMessage must not be answered twice.

    ``gate`` used to append a ToolMessage for the held call immediately, and ``confirm`` appended a
    SECOND ToolMessage for the same ``tool_call_id`` once the user said yes. Real Bedrock rejects a
    thread with two toolResults against one toolUse (ValidationException) — this would have broken
    the very first confirmed booking. Assert there is exactly one ToolMessage per tool_call_id
    across the full message history after a commit.
    """
    factory = scripted_factory(
        [AIMessage(content="", tool_calls=[HOLD_CALL]), AIMessage(content="Booked!")]
    )
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config()

    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    result = await graph.ainvoke(Command(resume={"confirmed": True}), config=config)

    from collections import Counter

    from langchain_core.messages import ToolMessage

    tool_call_ids = [m.tool_call_id for m in result["messages"] if isinstance(m, ToolMessage)]
    counts = Counter(tool_call_ids)
    assert counts["call_hold_1"] == 1, (
        f"call_hold_1 answered {counts['call_hold_1']} times, expected exactly 1: {tool_call_ids}"
    )


async def test_declined_hold_answers_the_tool_call_id_exactly_once() -> None:
    """Same regression as the yes path, for the no path — decline must also answer only once."""
    factory = scripted_factory(
        [AIMessage(content="", tool_calls=[HOLD_CALL]), AIMessage(content="No problem.")]
    )
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config()

    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    result = await graph.ainvoke(Command(resume={"confirmed": False}), config=config)

    from collections import Counter

    from langchain_core.messages import ToolMessage

    tool_call_ids = [m.tool_call_id for m in result["messages"] if isinstance(m, ToolMessage)]
    counts = Counter(tool_call_ids)
    assert counts["call_hold_1"] == 1


async def test_spoken_yes_commits_identically_to_a_tap() -> None:
    """Voice reuses the gate untouched: a spoken 'yes' resumes the same run (ADR-0012, INV-011)."""
    factory = scripted_factory([AIMessage(content="", tool_calls=[HOLD_CALL])])
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config()

    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    # The voice stage forwards the transcript verbatim — it does not decide what "yes" means.
    await graph.ainvoke(Command(resume="yes please, book it"), config=config)

    assert len(await backend.my_bookings(USER)) == 1


async def test_reads_do_not_pause() -> None:
    """Tier-0 reads run without a gate — only writes interrupt."""
    read_call = {
        "name": "search_providers",
        "args": {"query": ""},
        "id": "call_read_1",
        "type": "tool_call",
    }
    factory = scripted_factory(
        [
            AIMessage(content="", tool_calls=[read_call]),
            AIMessage(content="I found Geoffrey's Salon and Downtown Cuts."),
        ]
    )
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=factory)

    result = await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=_config()
    )

    assert "__interrupt__" not in result
    assert "Geoffrey" in result["messages"][-1].content


async def test_mixed_batch_answers_every_call_exactly_once() -> None:
    """A read + two writes in one model turn: every tool_call_id gets exactly one answer.

    Regression guard alongside the yes/no single-write tests above — this is the batch-handling fix
    (dropped sibling tool_call_ids used to break the Converse API thread on the model's next call).
    """
    from collections import Counter

    from langchain_core.messages import ToolMessage

    read_call = {
        "name": "search_providers",
        "args": {"query": ""},
        "id": "call_read_1",
        "type": "tool_call",
    }
    write_call_2 = {**HOLD_CALL, "id": "call_hold_2"}
    factory = scripted_factory(
        [
            AIMessage(content="", tool_calls=[read_call, HOLD_CALL, write_call_2]),
            AIMessage(content="Booked!"),
        ]
    )
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config()

    result = await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    assert "__interrupt__" in result

    tool_messages_before_resume = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    ids_before = [m.tool_call_id for m in tool_messages_before_resume]
    assert ids_before.count("call_read_1") == 1
    assert ids_before.count("call_hold_2") == 1, "the second write must be refused, not dropped"
    assert "call_hold_1" not in ids_before, "the held write is answered only by confirm, later"

    final = await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    all_tool_messages = [m for m in final["messages"] if isinstance(m, ToolMessage)]
    counts = Counter(m.tool_call_id for m in all_tool_messages)
    assert counts["call_hold_1"] == 1
    assert counts["call_read_1"] == 1
    assert counts["call_hold_2"] == 1


async def test_graph_fails_closed_without_a_principal() -> None:
    """No verified principal → the tool refuses; the graph cannot act (FR-012)."""
    factory = scripted_factory([AIMessage(content="", tool_calls=[HOLD_CALL])])
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=factory)

    with pytest.raises(PermissionError):
        await graph.ainvoke(
            {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None},
            config={"configurable": {"thread_id": "u1:sess-1"}},
        )


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ({"confirmed": True}, Confirmation.YES),
        ({"confirmed": False}, Confirmation.NO),
        ("yes", Confirmation.YES),
        ("Yes please, book it", Confirmation.YES),
        ("yeah", Confirmation.YES),
        ("yes please", Confirmation.YES),
        ("sure, go ahead", Confirmation.YES),
        ("no", Confirmation.NO),
        ("no, wait", Confirmation.NO),
        ("never mind", Confirmation.NO),
        ("what time was that?", Confirmation.UNCLEAR),
        ("can you make it 3pm instead", Confirmation.UNCLEAR),
        # A leading affirmative carrying a DIFFERENT request must not commit what was held. These
        # are the barge-in shapes: a backchannel "yeah"/"sure" spoken over the restatement, whose
        # transcript then resumes the gate.
        ("yeah, actually make it Wednesday", Confirmation.UNCLEAR),
        ("yes but can you check the evening", Confirmation.UNCLEAR),
        ("sure, with someone else though", Confirmation.UNCLEAR),
        ("ok how much is it", Confirmation.UNCLEAR),
        ("", Confirmation.UNCLEAR),
        (None, Confirmation.UNCLEAR),
        # --- Real speech, verbatim from the 2026-08-21 call that looped four times ---------------
        # STT transcribes disfluencies faithfully, and they land in exactly the slot the matcher
        # reads. Every one of these classified as UNCLEAR before the fix, so no spoken yes could
        # ever commit and no spoken stop could ever cancel.
        ("Uh, yes, book it.", Confirmation.YES),
        ("Ah, yes, yes, do it.", Confirmation.YES),
        ("Stop. Stop it. S-", Confirmation.NO),
        ("Um, no thanks", Confirmation.NO),
        ("so, do it", Confirmation.YES),
        ("okay so, yes", Confirmation.YES),
        # --- Guards: stripping fillers must not loosen the match -------------------------------
        # Only the first MEANINGFUL word decides. A yes later in the sentence must never book.
        ("no, yes I mean tomorrow", Confirmation.NO),
        # A filler alone carries no decision.
        ("uh", Confirmation.UNCLEAR),
        ("um, uh", Confirmation.UNCLEAR),
        # Answering a different question is still not a confirmation.
        ("Around 2:00 will be good.", Confirmation.UNCLEAR),
        # --- Real speech, verbatim from the 2026-08-25 call that committed without consent ------
        # Asked "shall I go ahead?", the caller replied at length that the assistant must be
        # explicit about what it is doing BEFORE adding anything — and the reply opened with
        # "Yeah". The old matcher read the first meaningful word and committed the waitlist join.
        # The caller was refusing to be assumed at, and was booked for it.
        (
            "Yeah. Then if it's a proposition, you say, Would you like me to add the wait list "
            "tomorrow at this time for the haircut? But you do not tell, Okay, wait list, join, "
            "blah blah blah. So it doesn't make any sense, right? So you must be specific about "
            "and explicit about what you're doing.",
            Confirmation.UNCLEAR,
        ),
        # The same shape, shorter: an instruction about WHAT to do is not a yes to doing it now.
        ("Yeah, put me on the wait list, please, for tomorrow.", Confirmation.UNCLEAR),
        # A question that happens to open affirmatively.
        ("Yeah but what time is it?", Confirmation.UNCLEAR),
        ("Sure, but how much does it cost?", Confirmation.UNCLEAR),
        # Agreement with the CONVERSATION, not authorisation of the action.
        ("Yes, I was asking about the other salon.", Confirmation.UNCLEAR),
        ("Correct, that is what I said, but change the time.", Confirmation.UNCLEAR),
        # A qualified yes is not a yes yet — the qualification is exactly what needs answering.
        ("Yes, but not at that price.", Confirmation.UNCLEAR),
        ("Yeah, though I'd rather have the Friday one instead.", Confirmation.UNCLEAR),
        # --- Guards: the length rule must not break real consent -------------------------------
        # A long answer CAN consent, when it says so outright rather than merely opening warmly.
        ("Yes please, go ahead and book it for me.", Confirmation.YES),
        ("Okay that sounds good to me, book it.", Confirmation.YES),
        # ...but not when it carries a negation, whatever that negation attaches to.
        ("Yes, but don't book it just yet please.", Confirmation.UNCLEAR),
        # A clear decline still lands as NO however it opens.
        ("Actually no, hold on a second please.", Confirmation.NO),
        # --- Real speech, verbatim from the 2026-08-25 12:20 call that would not book -----------
        # The mirror image of the incident above: there a long "Yeah..." committed wrongly, here a
        # genuine instruction to book was refused three times. STT drops the trailing word of a
        # short command far more readily than a middle one, so "Yes, book it" arrived as
        # "...Yes, book" — six meaningful words, past the length rule, and no consent phrase
        # matched. The caller said yes three ways before anything was written.
        ("They ask like that. Yes, book", Confirmation.YES),
        ("As I said, just book it.", Confirmation.YES),
        (". Yes.", Confirmation.YES),
        # The truncations must stay instructions to ACT, not mere agreement. A bare verb with no
        # lead-in is not enough, and a negation anywhere still disqualifies.
        ("I was going to book something else entirely", Confirmation.UNCLEAR),
        # --- Guards: a CONDITIONAL yes is not a yes yet ----------------------------------------
        # Found while regression-testing the call above. "after" was missing from _NEGATION_WORDS
        # though "before" and "unless" were already there, so a yes with a condition hanging off
        # it committed — and the condition was the part still needing an answer. Probing the rest
        # of the family found six more. Each of these could change WHAT gets written.
        ("Yes, book it after you check the price first", Confirmation.UNCLEAR),
        ("Yes, book it once you check the price", Confirmation.UNCLEAR),
        ("Yes, book it when you have checked the price", Confirmation.UNCLEAR),
        ("Yes, book it if the price is right", Confirmation.UNCLEAR),
        ("Yes, book it though I want the earlier one", Confirmation.UNCLEAR),
        ("Yes, book it except make it 5pm", Confirmation.UNCLEAR),
        ("Yes, book it while you are at it", Confirmation.UNCLEAR),
        # ...but a yes EXTENDED is still a yes. "and" and "please" add to the instruction rather
        # than qualifying it, and refusing these would refuse ordinary consent — which is the
        # 2026-08-21 failure (four spoken yeses, nothing booked) coming back the other way.
        ("Yes, book it and send me the details", Confirmation.YES),
        ("Yes, book it please", Confirmation.YES),
        ("Don't just book it without telling me", Confirmation.NO),
    ],
)
def test_classify_confirmation(answer: Any, expected: Confirmation) -> None:
    """Conservative by design: only a clear yes books (a missed yes re-asks; a false yes books)."""
    assert classify_confirmation(answer) is expected


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        # --- Real speech, verbatim from the 2026-10-09 dev call: consent that must still book ---
        ("Yeah, that'd be great.", Confirmation.YES),
        ("Yes, yes.", Confirmation.YES),
        ("Yes please", Confirmation.YES),
        ("Yeah go ahead", Confirmation.YES),
        ("Sure, book it", Confirmation.YES),
        ("Yep", Confirmation.YES),
        # Also from that call, and re-asked: "that's" alone opened nothing. "that's fine" does now.
        ("That's fine, that's fine.", Confirmation.YES),
        ("Thats fine", Confirmation.YES),
        ("That's great, thanks", Confirmation.YES),
        ("That's perfect", Confirmation.YES),
        ("Fine, go ahead", Confirmation.YES),
        ("That's fine, Tuesday", Confirmation.UNCLEAR),
        # A hedge is not an opener, however agreeable it sounds.
        ("I guess so", Confirmation.UNCLEAR),
        ("Maybe, yeah", Confirmation.UNCLEAR),
        # --- Courtesy after a yes costs no re-ask, but cannot smuggle a change through ----------
        ("Sure thing", Confirmation.YES),
        ("OK thanks so much", Confirmation.YES),
        ("Yes thank you", Confirmation.YES),
        ("Yes thanks, Tuesday", Confirmation.UNCLEAR),
        # --- A terse yes that changes course commits nothing -----------------------------------
        # Each of these led with an affirmative inside four words, so each committed the ORIGINAL
        # hold. UNCLEAR, never NO: nothing the caller said declined, so the hold must stay open.
        ("Yeah, Tuesday instead", Confirmation.UNCLEAR),
        ("Yes but at ten", Confirmation.UNCLEAR),
        ("Yeah actually Friday", Confirmation.UNCLEAR),
        ("Sure, wait", Confirmation.UNCLEAR),
        ("OK, different time", Confirmation.UNCLEAR),
        ("yeah, but which shop?", Confirmation.UNCLEAR),
        ("Yes, 3pm", Confirmation.UNCLEAR),
        ("Yes, no", Confirmation.UNCLEAR),
        ("Do it, Tuesday", Confirmation.UNCLEAR),
        # --- Hesitation: allowed between the words of a yes, not trailing after it -------------
        ("Yes, uh, book it", Confirmation.YES),
        ("Yes, um", Confirmation.UNCLEAR),
    ],
)
def test_a_terse_yes_is_consent_only_when_nothing_after_it_changes_course(
    answer: str, expected: Confirmation
) -> None:
    """Up to four words, a leading affirmative used to be the whole verdict (2026-10-09).

    Every word after the lead must now agree or hesitate; any other word fails closed to UNCLEAR.
    """
    assert classify_confirmation(answer) is expected


@pytest.mark.parametrize(
    ("curly", "straight", "expected"),
    [
        # The long path: a curly negation must trip _NEGATION_WORDS exactly as a straight one does.
        # Unfolded, "don’t" matched nothing and "book it" committed.
        (
            "Yes please, don’t book it yet",
            "Yes please, don't book it yet",
            Confirmation.UNCLEAR,
        ),
        (
            "Don’t just book it without telling me",
            "Don't just book it without telling me",
            Confirmation.NO,
        ),
        # The terse path: a curly contraction in the tail must not cost a re-ask.
        ("Yeah, that’d be great.", "Yeah, that'd be great.", Confirmation.YES),
        ("That’s fine, that’s fine.", "That's fine, that's fine.", Confirmation.YES),
        # Every apostrophe look-alike, not just the one gpt-4o-transcribe happens to emit today.
        ("Don’t", "Don't", Confirmation.NO),
        ("Don‘t", "Don't", Confirmation.NO),
        ("Donʼt", "Don't", Confirmation.NO),
        ("Don＇t", "Don't", Confirmation.NO),
    ],
)
def test_a_curly_apostrophe_classifies_exactly_like_a_straight_one(
    curly: str, straight: str, expected: Confirmation
) -> None:
    """The transcription model can emit U+2019; every word list here spells "don't" with U+0027."""
    assert classify_confirmation(straight) is expected
    assert classify_confirmation(curly) is expected


async def test_spoken_yes_with_a_filler_commits() -> None:
    """A real spoken "Uh, yes, book it." must book (the 2026-08-21 regression).

    This is the VOICE route to commit, which had no coverage: a tapped card sends the structured
    ``{"confirmed": True}``, but spoken words travel as a plain string through
    ``classify_confirmation``. Every affirmative case in this file's parametrised table was typed
    clean, so the one thing voice actually sends — a disfluency-prefixed sentence — was never
    exercised, and it classified as UNCLEAR. Nothing could be booked by voice at all.
    """
    factory = scripted_factory([AIMessage(content="", tool_calls=[HOLD_CALL])])
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config()

    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    await graph.ainvoke(Command(resume="Uh, yes, book it."), config=config)

    bookings = await backend.my_bookings(USER)
    assert len(bookings) == 1, "a spoken yes with a filler must commit"
    assert bookings[0].status is BookingStatus.CONFIRMED
    assert backend._holds == {}, "the hold must be consumed by the commit"


async def test_spoken_stop_releases_the_hold() -> None:
    """ "Stop. Stop it." must cancel, not be ignored.

    The caller said this twice and the gate kept asking, because the matcher split only on commas
    and never saw the word before the full stop.
    """
    factory = scripted_factory([AIMessage(content="", tool_calls=[HOLD_CALL])])
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config()

    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    await graph.ainvoke(Command(resume="Stop. Stop it."), config=config)

    assert await backend.my_bookings(USER) == []
    assert backend._holds == {}, "a spoken stop must release the hold"


async def test_unclear_cap_releases_the_hold_after_repeated_attempts() -> None:
    """The give-up cap must terminate the loop across SEPARATE resumes, not just within one.

    The counter is a node local while LangGraph replays the node body on every resume, which looks
    like it should reset the tally. It does not: the replay re-runs the whole loop and re-consumes
    every earlier answer, rebuilding ``attempts`` to its true running total. This test pins that —
    each ``ainvoke`` is its own resume, and the release must still happen on the fourth.

    Worth keeping regardless of the mechanism: it asserts the property the caller depends on — a
    gate that cannot be answered eventually lets go of the hold instead of asking forever.
    """
    factory = scripted_factory([AIMessage(content="", tool_calls=[HOLD_CALL])])
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config()

    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )

    # Three unintelligible answers: the hold stays open and the gate keeps asking. Nothing in them
    # asks for something else ("the other place" would end the gate at once — P7).
    for _ in range(3):
        await graph.ainvoke(Command(resume="mmm sorry what was that"), config=config)
        assert len(backend._holds) == 1

    # The fourth exceeds the cap: the hold is released rather than left to expire.
    result = await graph.ainvoke(Command(resume="mmm sorry what was that"), config=config)

    assert backend._holds == {}, "past the cap the hold must be released"
    assert await backend.my_bookings(USER) == [], "nothing may be booked without a clear yes"
    assert "__interrupt__" not in result, "the loop must stop, not ask a fifth time"
    state = await graph.aget_state(config)
    assert not state.interrupts
    assert state.values["pending_confirmation"] is None


def test_completion_claims_are_detected_but_pending_phrasing_is_not() -> None:
    """A side reply may never tell the caller something is booked while it is not (2026-08-21).

    The caller heard "That's confirmed — your haircut is booked" while the brain logs recorded
    ZERO commits. A prompt rule alone cannot guarantee this, so the reply is checked structurally.
    The discrimination that matters: completed-state wording is rejected, while ordinary
    pending-state questions ("shall I book it?") must pass untouched, or the gate could never ask.
    """
    from concierge.brain.graph import _claims_completion

    # False claims — every one of these was heard on the call while nothing was committed.
    assert _claims_completion("That's confirmed — your haircut is booked for Saturday.")
    assert _claims_completion("Your men's haircut at QuickClips is booked for Saturday.")
    assert _claims_completion("The appointment is set for two in the afternoon.")
    assert _claims_completion("I've booked that for you.")

    # Legitimate pending-state phrasing — must NOT be rejected.
    assert not _claims_completion("Shall I go ahead and book it?")
    assert not _claims_completion("It's 35 Australian dollars. Would you like me to book it?")
    assert not _claims_completion("Please answer yes or no to continue.")
    assert not _claims_completion("I can book that for you — yes or no?")


async def test_side_reply_never_announces_a_booking_that_has_not_happened() -> None:
    """End to end: a model that claims completion mid-gate is overridden, not relayed.

    Structural, not advisory — the fallback is spoken instead. Nothing is lost: the caller is still
    asked to confirm, which is the whole point of the pause.
    """
    # The hold call, then a side model that (wrongly) reports success while the hold is pending.
    factory = scripted_factory(
        [
            AIMessage(content="", tool_calls=[HOLD_CALL]),
            AIMessage(content="That's confirmed — your haircut is booked for Saturday."),
        ]
    )
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config()

    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    result = await graph.ainvoke(Command(resume="what time was that again?"), config=config)

    spoken = str(result.get("__interrupt__", ""))
    assert "is booked" not in spoken, "a pending gate must never claim the booking exists"
    assert await backend.my_bookings(USER) == [], "and nothing may actually be committed"
    assert len(backend._holds) == 1, "the hold stays open, still awaiting a real yes"


class RecordingModel(ScriptedModel):
    """A :class:`ScriptedModel` that also keeps every message list it was asked to answer."""

    def __init__(self, responses: list[AIMessage]) -> None:
        super().__init__(responses)
        self.seen: list[list[Any]] = []

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.seen.append(list(messages))
        return await super().ainvoke(messages, config, **kwargs)


async def test_side_reply_answers_only_from_tool_results_never_invents_open_days() -> None:
    """Dev call d3a55502, 27 Nov 2026: asked at the gate "what are the next available days?", the
    side model (which holds no tools) was told to answer "from what you know" and said "Tuesday's
    the only closed day, the days around it are open, starting Monday the thirtieth, then
    Wednesday the second". Every day from Tuesday on had come back empty.

    Through the real graph: the question is answered with read tools now (golden round 5, FX-10,
    PT-05), told to state no free time a tool result has not shown and never to call a day closed
    or open; and the system prompt it is served carries the opening-hours rule."""
    model = RecordingModel([AIMessage(content="", tool_calls=[HOLD_CALL])])
    backend = StubBackend(now=NOW)
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    config = _config("u1:side-reply-grounding")

    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    before = len(model.seen)
    await graph.ainvoke(
        Command(resume="But what do they have aside Tuesday? What are the next available days?"),
        config=config,
    )

    side_calls = model.seen[before:]
    assert len(side_calls) == 1, "one unclear answer, one side call"
    system, *_, instruction = side_calls[0]
    told = str(instruction.content)
    assert "still on hold" in told
    assert "from what you know" not in told, "never answered from memory"
    assert "You may call the read tools" in told
    assert "never state a booking's status, a free time or opening hours" in told
    assert "Never say a venue is open or closed on a day" in told
    assert 'never "closed"' in told
    assert "Free times are not opening hours." in str(system.content)
    assert len(backend._holds) == 1, "the hold stays open while the question is answered"


async def test_criticising_the_assistant_does_not_commit_the_hold() -> None:
    """The 2026-08-25 incident: a complaint that OPENS with "Yeah" must not book (INV-005).

    Asked "shall I go ahead?", the caller answered at length that the assistant had to be explicit
    about what it was doing before adding anyone to anything. The old matcher read the first
    meaningful word — "Yeah" — classified YES, and committed the waitlist join. The user was
    telling it to stop assuming consent, and it assumed consent from the telling.

    This asserts through the REAL graph rather than through ``classify_confirmation`` alone,
    because the classifier's verdict is only interesting insofar as it reaches (or fails to reach)
    a write. The unit table proves the reading; this proves nothing was written, the hold survived,
    and the gate is still pending — so the user gets asked again instead of billed.
    """
    factory = scripted_factory([AIMessage(content="", tool_calls=[HOLD_CALL])])
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config()

    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    await graph.ainvoke(
        Command(
            resume=(
                "Yeah. Then if it's a proposition, you say, Would you like me to add the wait "
                "list tomorrow at this time for the haircut? But you do not tell, Okay, wait "
                "list, join, blah blah blah. So it doesn't make any sense, right? So you must be "
                "specific about and explicit about what you're doing."
            )
        ),
        config=config,
    )

    assert await backend.my_bookings(USER) == [], "a criticism must never commit a booking"
    assert backend._holds, "the hold must SURVIVE an unclear answer, not be released"
    state = await graph.aget_state(config)
    assert state.interrupts, "the gate must still be pending, waiting for a real yes or no"
    # It re-asks rather than guessing — the whole point of failing closed here.
    assert "clarification_needed" in state.interrupts[0].value


# --- gate resume must not replay the side reply -----------------------------------------------


async def test_a_resume_does_not_re_run_the_side_reply_for_an_earlier_unclear_answer() -> None:
    """The side model must answer each UNCLEAR answer ONCE, not again on every later resume.

    Regression, measured on a live call 2026-08-26. ``confirm`` loops ``interrupt()`` inside the
    UNCLEAR ``while``, and LangGraph replays the WHOLE node body on each resume — so the resume
    carrying the user's "yes" re-ran ``_side_reply`` for the PREVIOUS unclear answer before
    consuming the yes. The brain logged two ``node=side_reply`` calls with byte-identical
    ``input=8273``, and the caller heard the previous turn's question repeated verbatim:

        BOT: Yes, Thursday at three is free at QuickClips Express. Shall I go ahead and book it?
        YOU: Uh, yes, please go ahead and book it.
        BOT: Yes, Thursday at three is free at QuickClips Express. Shall I go ahead and book it?
        BOT: ...is confirmed.

    The stale question is spoken because ``_side_reply``'s output is not internal reasoning — it
    rides the interrupt payload as ``assistant_reply`` and the voice renderer speaks it
    (``transport/rtvi.py:151``). Replaying it re-asks a question the user has already answered.

    The counter is deliberately NOT the thing under test: ``attempts`` still relies on the replay
    (see ``test_unclear_cap_releases_the_hold_after_repeated_attempts``). Only the model call is
    suppressed.
    """
    factory = scripted_factory([AIMessage(content="", tool_calls=[HOLD_CALL])])
    model = factory(None, None)
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config("u1:no-replay")

    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    calls_after_hold = model.calls

    # One unclear answer -> exactly one side-model call.
    await graph.ainvoke(Command(resume="is that time actually free?"), config=config)
    calls_after_unclear = model.calls
    assert calls_after_unclear == calls_after_hold + 1, (
        "an unclear answer must cost exactly one side-model call"
    )

    # The resume carrying the YES must NOT re-run the side call for the earlier unclear answer.
    await graph.ainvoke(Command(resume="yes please, book it"), config=config)
    side_calls_on_resume = (
        model.calls - calls_after_unclear - 1
    )  # -1 for the post-commit agent turn
    assert side_calls_on_resume == 0, (
        "the resume replayed the earlier unclear answer's side-model call: the caller hears the "
        f"previous turn's question again ({side_calls_on_resume} extra call(s))"
    )

    bookings = await backend.my_bookings(USER)
    assert len(bookings) == 1, "the yes must still commit"


async def test_the_replayed_reply_text_is_preserved_on_the_interrupt_payload() -> None:
    """Suppressing the replayed CALL must not drop ``assistant_reply`` from the payload.

    ``gate_summary_text`` prefers ``assistant_reply`` over ``summary`` precisely so a re-ask does
    not re-read the whole proposal aloud (rtvi.py:145-153). If the fix skipped the model call and
    also dropped the text, every re-ask would regress to speaking the full summary again — the
    stuck-loop symptom that change existed to fix.
    """
    factory = scripted_factory([AIMessage(content="", tool_calls=[HOLD_CALL])])
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config("u1:reply-kept")

    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    await graph.ainvoke(Command(resume="how much was that again?"), config=config)

    state = await graph.aget_state(config)
    payload = state.interrupts[0].value
    assert payload.get("assistant_reply"), "the re-ask must still carry spoken text"
    assert payload.get("summary"), "the canonical action text must survive for the card"

    # A second unclear answer replays the first, then answers the second: the payload must carry
    # the SECOND answer's reply, not a stale one.
    await graph.ainvoke(Command(resume="sorry what?"), config=config)
    state2 = await graph.aget_state(config)
    assert state2.interrupts[0].value.get("assistant_reply"), "later re-asks still carry text"


async def test_the_side_reply_cost_stays_flat_across_repeated_unclear_answers() -> None:
    """Replay cost was QUADRATIC, not a single duplicate — the worst case is the common one.

    LangGraph replays the whole node body on every resume, re-consuming each earlier answer, so
    the Nth unclear answer re-ran the side model N times. Measured on the pre-fix code with three
    questions asked at the gate and then a yes:

        unclear #1  +1     unclear #2  +2     unclear #3  +3     the yes  +4   (10 total)

    The caller would have heard THREE stale questions replayed before the booking confirmed. The
    single repeat reported from the live call was the one-unclear-answer case; a caller who asks
    two or three things at the gate — which is exactly what a gate invites — gets progressively
    worse.

    Each unclear answer must now cost exactly one side call, and the yes none at all:

        unclear #1  +1     unclear #2  +1     unclear #3  +1     the yes  +0   (3 total)
    """
    factory = scripted_factory([AIMessage(content="", tool_calls=[HOLD_CALL])])
    model = factory(None, None)
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config("u1:flat-cost")

    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    previous = model.calls

    for index, question in enumerate(
        ["how much was it?", "who is the stylist?", "what time again?"], start=1
    ):
        await graph.ainvoke(Command(resume=question), config=config)
        delta = model.calls - previous
        assert delta == 1, (
            f"unclear answer #{index} cost {delta} side-model calls, not 1 — "
            f"{delta - 1} earlier answer(s) were replayed and re-spoken"
        )
        previous = model.calls

    await graph.ainvoke(Command(resume="yes please, book it"), config=config)
    # Exactly one call: the post-commit agent turn. Any more is a replayed side reply.
    delta = model.calls - previous
    assert delta <= 1, f"the yes replayed {delta - 1} stale side reply/replies"

    bookings = await backend.my_bookings(USER)
    assert len(bookings) == 1, "the yes must still commit after several unclear answers"
    assert bookings[0].status is BookingStatus.CONFIRMED


# --- the cancel gate ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        # "Shall I cancel your haircut on Friday?" — the action read back is the word said.
        ("Cancel it", Confirmation.YES),
        ("Cancel.", Confirmation.YES),
        ("cancel that", Confirmation.YES),
        ("Yes, cancel it", Confirmation.YES),
        ("Actually, cancel it", Confirmation.YES),
        ("Cancel the booking", Confirmation.YES),
        ("Okay cancel that please", Confirmation.YES),
        ("Yes please go ahead and cancel it", Confirmation.YES),
        ("yes", Confirmation.YES),
        # Every other no-word still declines, and keeping it is a no here.
        ("No", Confirmation.NO),
        ("Don't cancel", Confirmation.NO),
        ("No, don't cancel it", Confirmation.NO),
        ("Stop", Confirmation.NO),
        ("Wait", Confirmation.NO),
        ("Never mind", Confirmation.NO),
        ("Keep it", Confirmation.NO),
        ("Leave it, thanks", Confirmation.NO),
        # A qualified cancel is not a cancel yet.
        ("yes but not yet", Confirmation.UNCLEAR),
        ("cancel it, but not yet", Confirmation.UNCLEAR),
        ("Cancel it after I check the price", Confirmation.UNCLEAR),
        ("please don't cancel", Confirmation.UNCLEAR),
    ],
)
def test_at_a_cancel_gate_cancel_agrees_and_every_other_no_word_declines(
    answer: str, expected: Confirmation
) -> None:
    assert classify_confirmation(answer, "cancel") is expected


@pytest.mark.parametrize("action", [None, "create", "reschedule", "join_waitlist"])
@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        # Said to "Shall I book…?", "cancel" can only mean drop it: these read as they always did.
        ("Cancel it", Confirmation.NO),
        ("Cancel.", Confirmation.NO),
        ("Actually, cancel it", Confirmation.NO),
        ("Yes, cancel it", Confirmation.UNCLEAR),
        ("Yes please go ahead and cancel it", Confirmation.UNCLEAR),
        ("Keep it", Confirmation.UNCLEAR),
    ],
)
def test_every_other_gate_reads_cancel_as_before(
    action: str | None, answer: str, expected: Confirmation
) -> None:
    assert classify_confirmation(answer, action) is expected
