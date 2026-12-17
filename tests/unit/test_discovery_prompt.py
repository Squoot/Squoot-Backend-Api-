"""The discovery rule describes the flow the tools now support: WHERE, WHAT, WHO, HISTORY.

Since the 2026-12-12 streamline the search mechanics (where, what, when, who, a named country, a
named business) are stated once, in the search tools' own texts, and asserted there; the prompt
rule keeps only what crosses tools. The caller's history lives in `discovery.confirm-the-usual-
first`.

The tools changed shape — a kind of service is a ``category`` picked off ``list_categories``, a
named business is ``query``, a position may be last-known — and a prompt still describing the
old flow tells the model to do things that no longer work (put "barber" in ``query``). The rule
and the tool docstrings also used to CONTRADICT each other: ``where_am_i`` said "call this BEFORE
searching" while the rule said not to call it first.
"""

from __future__ import annotations

import pytest

from concierge.brain.prompt_rules import RULES
from concierge.tools import build_tools
from concierge.tools.backend import StubBackend


@pytest.fixture
def rule() -> str:
    return next(r.text for r in RULES if r.id == "discovery.know-where-to-search")


@pytest.fixture
def tool_descriptions() -> dict[str, str]:
    return {t.name: t.description for t in build_tools(StubBackend())}


def test_what_is_a_category_off_the_list_never_a_word_in_query(
    rule: str, tool_descriptions: dict[str, str]
) -> None:
    assert "CLOSEST `list_categories` name" in rule
    assert "`query` is a business name only" in rule
    search = " ".join(tool_descriptions["search_providers"].split())
    assert "Never a place and never a kind of service" in search


def test_a_last_known_position_is_said_to_be_last_known(
    tool_descriptions: dict[str, str],
) -> None:
    assert "where the caller WAS last time" in tool_descriptions["search_providers"]
    assert "near where you were last time" in tool_descriptions["where_am_i"]


def test_a_service_search_with_no_place_asks_instead_of_searching_everywhere(
    rule: str, tool_descriptions: dict[str, str]
) -> None:
    assert "ask which suburb or city only when a tool says it has no position" in rule
    assert "never run across the whole country" in tool_descriptions["search_providers"]


def test_history_offers_the_usual_before_searching() -> None:
    """A service with no place named is offered the place they went before (BK-02, ME-01), but
    not when they asked for somewhere near them (BK-03)."""
    from concierge.brain.prompt_rules import rule_by_id

    usual = rule_by_id("discovery.confirm-the-usual-first").text
    assert "name a service but no venue and no staff member" in usual
    assert "not when they ask for somewhere near them" in usual


def test_the_rule_still_forbids_reporting_an_unsearched_place_as_empty(rule: str) -> None:
    assert "never say a place has nothing when you could not search it" in rule


def test_where_am_i_no_longer_tells_the_model_to_call_it_before_searching(
    tool_descriptions: dict[str, str],
) -> None:
    text = tool_descriptions["where_am_i"]
    assert "BEFORE searching" not in text
    assert "do NOT need this before a search" in text
    assert "last_known" in text


def test_search_providers_documents_where_what_who(tool_descriptions: dict[str, str]) -> None:
    text = tool_descriptions["search_providers"]
    for part in ("WHERE", "WHAT", "WHO", "list_categories", "`category`", "never run across"):
        assert part in text
    assert "``service``" not in text and "service:" not in text


def test_list_categories_tells_the_model_to_pick_the_closest_name(
    tool_descriptions: dict[str, str],
) -> None:
    text = tool_descriptions["list_categories"]
    assert "CLOSEST name" in text
    assert "skin fade" in text and "Barbershops" in text


def test_list_categories_can_be_called_alongside_other_tools(
    tool_descriptions: dict[str, str],
) -> None:
    # "Call this BEFORE a search" bought a model round of its own; its answer is needed only
    # before the search uses it.
    text = tool_descriptions["list_categories"]
    assert "BEFORE a search" not in text
    assert "before you use" in text and "alongside" in text


def test_a_search_that_returned_venues_is_not_rerun_just_for_a_window(rule: str) -> None:
    assert "Do not search again just to add a day unless the request changed" in rule


def test_pricing_tells_the_model_to_say_from_prices_as_from(
    tool_descriptions: dict[str, str],
) -> None:
    text = tool_descriptions["get_service_pricing"]
    assert "from $40" in text and "price_type" in text


def test_my_bookings_documents_the_history_window(tool_descriptions: dict[str, str]) -> None:
    text = tool_descriptions["my_bookings"]
    assert "include_past" in text and "book again" in text


def test_an_empty_treatment_search_is_retried_by_business_type(rule: str) -> None:
    assert "retry by the business type" in rule


# The Settings tip is given in code, once per call and only when no place was named
# (`tools/__init__.py`, `_first_time_in_this_call(config, "location_off")`), and tested in
# `test_location_status_nudge.py`; the prompt no longer repeats it.


def test_when_rides_the_same_search_between_what_and_who(
    tool_descriptions: dict[str, str],
) -> None:
    # A general search is WHERE + WHAT + WHEN: the day and time go into `search_providers` itself,
    # so the booking system drops venues where nobody is free instead of the model sweeping them.
    search = tool_descriptions["search_providers"]
    assert "``date``" in search and "``from_time``/``to_time``" in search
    assert "only venues where someone is free then come back" in search


def test_a_staff_name_never_goes_into_a_search(tool_descriptions: dict[str, str]) -> None:
    search = tool_descriptions["search_providers"]
    assert "A staff member's name never goes into a search" in search
    assert "``staff_name``" in search


def test_a_time_already_gone_today_still_gets_the_shortlist() -> None:
    # Eval at ecf43a6: "today at 5pm" asked after 10pm. In 2 of 5 runs the model searched, then
    # replied only "5pm today has already gone, shall I look at tomorrow?" and named none of the
    # venues it found.
    from concierge.brain.prompt_rules import rule_by_id

    text = rule_by_id("discovery.no-pricing-or-times-before-a-pick").text
    assert "A time already passed today: say so in a clause" in text
    assert "still give the shortlist for the next day" in text


def test_the_availability_filter_rule_does_not_forbid_it() -> None:
    """Rules in pairs: the filter rule's "never quietly drop the constraint" must not read as
    forbidding the shortlist for a time that has already gone."""
    from concierge.brain.prompt_rules import rule_by_id

    text = rule_by_id("discovery.no-pricing-or-times-before-a-pick").text
    assert "Never quietly drop the constraint" in text
    assert "already passed today" in text
    assert "still give the shortlist" in text


def test_a_named_business_is_searched_without_a_day_or_time(
    tool_descriptions: dict[str, str],
) -> None:
    # Eval at 5b270f5: "Sharp & Co Barbers, Monday at 3" put the day and time into the name search.
    # A place they named with nobody free then drops out of a timed search and reads as "can't
    # find it"; the day and time belong to `get_availability` once the place is found.
    from concierge.brain.prompt_rules import rule_by_id

    named = rule_by_id("discovery.stated-time-is-the-window").text
    assert "find it by name with no day or time" in named
    assert "give their day and time to `get_availability`" in named
    assert "unless they named the business" in tool_descriptions["search_providers"]


def test_a_named_country_goes_straight_into_country_as_its_iso_code(
    tool_descriptions: dict[str, str],
) -> None:
    # A Brisbane caller asked for "a hair salon in UK London" and was offered Londonderry: the
    # whole phrase went into `area`, scoped to Australia. The country is its own argument, and the
    # model maps the caller's word onto an ISO code itself — no alias table does it for them.
    # On 2026-10-08 "a haircut in London, UK" also spent a whole model round on `list_areas`
    # before searching; the search checks the country itself and lists the covered ones if not.
    search = " ".join(tool_descriptions["search_providers"].split())
    assert "``country``" in search and "ISO 3166-1 alpha-2" in search
    assert "do not call ``list_areas`` first" in search
    assert "Never put the country inside ``area``" in search
    assert "own country first" in search


def test_list_areas_is_for_where_squoot_is_and_never_a_step_before_a_search(
    tool_descriptions: dict[str, str],
) -> None:
    text = " ".join(tool_descriptions["list_areas"].split())
    assert "only when the caller asks where Squoot is available" in text
    assert "does NOT need it first" in text
    assert 'never need it for a plain "near me" search' in text
    assert "``code``" in text and "``country``" in text
    assert "Returns names only" in text


def test_an_unrecognised_place_points_at_another_country_not_at_giving_up() -> None:
    from concierge.tools.backend import PlaceNotRecognized

    text = str(PlaceNotRecognized("London, UK"))
    assert "not understood" not in text
    assert "ISO code" in text and "`country`" in text
    assert "list_areas" not in text, "the recovery costs a list_areas round before the search"
    assert "ask the caller for a nearby suburb or city" in text


def test_the_voice_agent_hands_over_the_place_and_country_word_for_word() -> None:
    # The fast voice agent rewords the request it delegates; a paraphrase that drops "UK" from
    # "London, UK" sends the brain to the caller's own country.
    from concierge.transport.delegation import ASK_THE_CONCIERGE_SCHEMA

    request = ASK_THE_CONCIERGE_SCHEMA.properties["request"]["description"]
    assert "place and any country the caller said word for word" in request
    assert "list_areas" not in ASK_THE_CONCIERGE_SCHEMA.description + request


def test_the_voice_agent_never_adds_near_me_to_a_named_place() -> None:
    # 2026-10-08: "a haircut in London, UK" was delegated with "near my current location" added,
    # two answers to where the caller wants to search.
    from concierge.transport.delegation import ASK_THE_CONCIERGE_SCHEMA

    request = " ".join(ASK_THE_CONCIERGE_SCHEMA.properties["request"]["description"].split())
    assert 'Say "near me" only when the caller named no place' in request
    assert '"my current location" to a request that names one' in request


def test_the_voice_agent_delegates_in_the_callers_own_voice() -> None:
    """2026-10-09, London: the voice agent delegated "Hi Ann is looking for a haircut in
    London, UK..." and "Ann chose Skin Fade...", and the brain answered in kind — the caller
    heard "Is there a time of day Ann prefers?" and "Skin Fade is booked for Ann". A request
    written as the caller says it ("I'd like...") gets an answer addressed to them."""
    from concierge.transport.delegation import ASK_THE_CONCIERGE_SCHEMA

    request = " ".join(ASK_THE_CONCIERGE_SCHEMA.properties["request"]["description"].split())
    assert "written as the caller would say it, in the first person" in request
    assert '"I\'d like a haircut in London, UK next Wednesday"' in request
    assert "Never use the caller's name" in request
    assert "never start with a greeting" in request
    # The old instruction invited the third-person paraphrase.
    assert "in your own words" not in request
