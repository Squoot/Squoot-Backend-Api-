"""The realtime agent must never ask the caller for something it was already given.

Session 95681185 (15 Sep 2026). Two questions, back to back, in a call that got nowhere:

    "Which area should I search around for West End — the city or suburb you mean?"
    "I can't safely check that yet because I don't have a timezone for West End.
     Please tell me the timezone to use."

Both were already answered before the caller spoke. Their coordinates were plumbed end to end,
their date and zone were seeded into the preload, and neither reached the point of use:

1. The realtime agent's prompt advertised SEVEN tools — ``current_date``, ``where_am_i``,
   ``search_providers`` and the rest. It has TWO: ``ask_the_concierge`` and ``submit_gate_answer``
   (``pipeline.py``: ``ToolsSchema(standard_tools=[ASK_THE_CONCIERGE_SCHEMA, GATE_ANSWER_SCHEMA])``).
   Told to call a tool that does not exist, a model does the next best thing available to it: it
   asks the caller.
2. The seed stated the caller's name, bookings and date, but never that their POSITION was known —
   so "search near them" was not something the agent knew it could rely on.

The rule these pin is one rule: a question the system can answer is a question the agent must not
ask. Tests here assert the two halves of it that are checkable — what the prompt claims it can do,
and what the seed actually tells it.
"""

from __future__ import annotations

from concierge.brain.voice_prompt import REALTIME_VOICE_SYSTEM_PROMPT
from concierge.voice_preload import VoicePreload, build_seed_conversation_items


def _seed_text(preload: VoicePreload, location: tuple[float, float] | None) -> str:
    items = build_seed_conversation_items(
        preload, instructions="INSTRUCTIONS", user_location=location
    )
    assert len(items) == 2, "a preload always seeds instructions + one context item"
    return items[1].content[0].text


def _preload() -> VoicePreload:
    return VoicePreload(display_name="Brian", bookings=())


class TestTheSeedSaysThePositionIsKnown:
    def test_a_known_position_is_stated_as_a_capability(self) -> None:
        """The incident in one assertion: the agent asked which suburb to search while holding the
        caller's coordinates."""
        text = _seed_text(_preload(), (-27.4833, 153.0117))
        assert "search near them by default" in text
        assert "do not ask which city or suburb" in text

    def test_near_them_is_only_the_default_when_no_place_was_named(self) -> None:
        """2026-10-08: told only "search near them", the agent delegated "a haircut in London,
        UK" with "near my current location" added — a named place and "near me" at once."""
        text = _seed_text(_preload(), (-27.4833, 153.0117))
        assert "when they name no place, search near them by default" in text
        assert 'When they DO name a place, that place is the search: never add "near me"' in text

    def test_the_coordinates_themselves_are_never_stated(self) -> None:
        """A latitude is useless to a voice model, unspeakable to a caller, and one more thing that
        can be read back or reasoned about. The agent needs the CAPABILITY, not the numbers."""
        text = _seed_text(_preload(), (-27.4833, 153.0117))
        assert "-27.4833" not in text
        assert "153.0117" not in text

    def test_no_position_never_claims_to_know_where_the_caller_is(self) -> None:
        """Absent is a supported state, and the agent must not have been told it knows. It is also
        not told it cannot search: the brain may remember where the caller was last time, so the
        agent delegates and asks the caller only if the concierge says it has no place."""
        text = _seed_text(_preload(), None)
        assert "Brian" in text
        assert "search near them" not in text
        assert "do not know where the caller is" in text
        assert "You know where the caller is" not in text
        assert "delegate" in text


class TestThePromptAdvertisesOnlyTheToolsThatExist:
    """A prompt naming a tool the session never registered is not a cosmetic error: it is an
    instruction the model cannot follow, and what it does instead is ask the caller."""

    def test_the_prompt_names_the_two_tools_the_session_actually_registers(self) -> None:
        assert "ask_the_concierge" in REALTIME_VOICE_SYSTEM_PROMPT
        assert "submit_gate_answer" in REALTIME_VOICE_SYSTEM_PROMPT

    def test_the_prompt_never_names_a_brain_tool_this_agent_cannot_call(self) -> None:
        for absent in (
            "current_date",
            "where_am_i",
            "search_providers",
            "get_availability",
            "get_service_pricing",
            "my_bookings",
            "hold_create_booking",
        ):
            assert absent not in REALTIME_VOICE_SYSTEM_PROMPT, absent

    def test_the_advertised_tools_match_the_session_exactly(self) -> None:
        """Asserted against the REAL schemas the pipeline sends, not a copy of their names — a tool
        renamed on one side and not the other is exactly how this drifted in the first place."""
        from concierge.transport.delegation import ASK_THE_CONCIERGE_TOOL_NAME
        from concierge.transport.gate_answer import GATE_ANSWER_TOOL_NAME

        for name in (ASK_THE_CONCIERGE_TOOL_NAME, GATE_ANSWER_TOOL_NAME):
            assert name in REALTIME_VOICE_SYSTEM_PROMPT, name


class TestThePromptForbidsAskingWhatIsAlreadyKnown:
    def test_it_forbids_asking_for_a_timezone(self) -> None:
        assert "never ask them for a timezone" in REALTIME_VOICE_SYSTEM_PROMPT

    def test_it_forbids_asking_which_area_before_delegating(self) -> None:
        """The agent no longer claims to know where the caller is (the brain may remember where
        they were last time and the agent cannot see that), so the rule is about ORDER: delegate
        first, and ask only when the concierge says it has no place to search."""
        assert "never ask which suburb before delegating" in REALTIME_VOICE_SYSTEM_PROMPT
        assert "has no place to search, ask which suburb or city" in REALTIME_VOICE_SYSTEM_PROMPT

    def test_the_prompt_no_longer_claims_the_agent_knows_where_the_caller_is(self) -> None:
        assert "you know where they are" not in REALTIME_VOICE_SYSTEM_PROMPT
        assert (
            "You do NOT know where the caller is unless you are told"
            in REALTIME_VOICE_SYSTEM_PROMPT
        )

    def test_the_history_offer_says_near_you_only_when_the_position_is_known(self) -> None:
        """With no position, "or look near you?" offers a search the concierge will refuse, and the
        caller is asked for a suburb a turn later than they should have been. The same rule the
        brain's discovery rule carries (``test_discovery_prompt.py``)."""
        assert '"near you" only if told you can search near them' in REALTIME_VOICE_SYSTEM_PROMPT
        assert "else asking which suburb or city" in REALTIME_VOICE_SYSTEM_PROMPT

    def test_it_names_delegation_as_what_to_do_instead_of_asking(self) -> None:
        """Forbidding the question is only half a rule — a model told not to ask still needs
        somewhere to go."""
        assert "delegate and let the answer come back" in REALTIME_VOICE_SYSTEM_PROMPT
