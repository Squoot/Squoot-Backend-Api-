"""Agent-parity prototypes (research 2026-12-11): the caller memory card and the reply grounding
check, each behind its own flag (default off).

Pure-function tests for both modules, then both through the real graph (``build_graph`` with a
``StubBackend`` and an injected model), asserting what the model was shown and how many times it
was called, since a flag that only looks right in a unit test proves nothing.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain import caller_memory
from concierge.brain import graph as graph_module
from concierge.brain.caller_memory import HEADER, MAX_CARD_CHARS, memory_card
from concierge.brain.graph import GROUNDING_MARK, build_graph
from concierge.brain.grounding import stated_claims, ungrounded_claims
from concierge.config import ModelTier, get_settings
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import Booking, BookingStatus, DataConsentKind
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

NOW = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)
USER = Principal(user_id="u1", display_name="Seo Park")


def _booking(
    days: int,
    *,
    service: str = "Men's Haircut",
    venue: str | None = "Sharp and Co. Barbers",
    staff: str = "Jo",
    status: BookingStatus = BookingStatus.COMPLETED,
    hour: int = 10,
    location: str | None = None,
) -> Booking:
    start = (NOW + timedelta(days=days)).replace(hour=hour)
    return Booking(
        booking_ref=f"b{days}{hour}",
        business_id="biz",
        business_name=venue,
        location_id="loc_valley",
        location_name=location,
        timezone="UTC",
        service=service,
        staff_name=staff,
        start_at=start,
        end_at=start + timedelta(minutes=45),
        status=status,
    )


# --- caller memory: the pure card ------------------------------------------------------------


def test_no_history_is_no_card() -> None:
    assert memory_card([], NOW) is None
    assert memory_card([_booking(-3, status=BookingStatus.CANCELLED)], NOW) is None


def test_card_names_the_usual_staff_habit_and_last_visit() -> None:
    history = [_booking(-7 * w) for w in (1, 2, 3)] + [_booking(-30, service="Beard Trim")]
    card = memory_card(history, NOW)
    assert card is not None and card.startswith(HEADER)
    assert (
        "Usual: Men's Haircut at Sharp and Co. Barbers (3 of their last 4 visits), with Jo" in card
    )
    # NOW is Friday 2026-12-11 09:00; the visits were Fridays at 10:00, so the last one was 6 days
    # and 23 hours ago.
    assert "Usually books: Fridays mornings." in card
    assert "Last visit: 6 days ago" in card


def test_card_names_the_usual_location_by_its_label_never_its_id() -> None:
    # Real-model evals (2026-12-11): a card naming only the business sent the model searching by
    # name, which finds every location of a multi-location business, and then asking which one.
    history = [_booking(-7 * w, location="Fortitude Valley") for w in (1, 2)]
    history.append(_booking(-21, location="West End"))
    card = memory_card(history, NOW)
    assert card is not None
    assert "Usual: Men's Haircut at Sharp and Co. Barbers, Fortitude Valley (3 of their" in card
    assert "loc_valley" not in card  # INV-003: a human label, never the id


def test_no_location_label_or_one_that_repeats_the_venue_adds_nothing() -> None:
    plain = memory_card([_booking(-7)], NOW)
    same = memory_card([_booking(-7, location="sharp and co. barbers")], NOW)
    assert plain is not None and same == plain
    assert "Usual: Men's Haircut at Sharp and Co. Barbers (1 of their" in plain


def test_masked_staff_is_never_named() -> None:
    card = memory_card([_booking(-7, staff="a stylist"), _booking(-14, staff="a stylist")], NOW)
    assert card is not None and "with" not in card.split("Usual:")[1].split("\n")[0]


def test_upcoming_bookings_are_listed_and_cancelled_ones_are_not() -> None:
    card = memory_card(
        [
            _booking(2, status=BookingStatus.CONFIRMED),
            _booking(3, status=BookingStatus.CANCELLED, service="Colour"),
        ],
        NOW,
    )
    assert card is not None
    assert "Already booked: Men's Haircut at Sharp and Co. Barbers" in card
    assert "Colour" not in card


def test_card_is_capped_by_whole_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    history = [_booking(-i, service="S" * 200, venue="V" * 200) for i in range(1, 4)]
    history += [_booking(i, status=BookingStatus.CONFIRMED, service="U" * 200) for i in (1, 2)]
    card = memory_card(history, NOW)
    with monkeypatch.context() as m:
        m.setattr(caller_memory, "MAX_CARD_CHARS", 100_000)
        uncapped = memory_card(history, NOW)
    assert card is not None and uncapped is not None
    assert len(card) <= MAX_CARD_CHARS < len(uncapped)
    kept, whole = card.split("\n"), uncapped.split("\n")
    # Whole lines only, kept from the front: the card is a prefix of the uncapped one, and
    # something was dropped.
    assert kept == whole[: len(kept)] and len(kept) < len(whole)


def test_staff_is_named_only_when_seen_at_least_twice() -> None:
    # FR-001: one visit with Jo is not a usual staff member.
    once = memory_card([_booking(-7)], NOW)
    assert once is not None and "with Jo" not in once
    twice = memory_card([_booking(-7), _booking(-14)], NOW)
    assert twice is not None and ", with Jo." in twice
    mixed = memory_card([_booking(-7), _booking(-14, staff="Sam")], NOW)
    assert mixed is not None and "with" not in mixed.split("Usual:")[1].split("\n")[0]


# --- grounding: the pure check ---------------------------------------------------------------

AVAIL = ToolMessage(
    content=(
        '{"days":[{"slots":[{"start_at":"2026-12-12T15:30:00+10:00",'
        '"when":"half past three in the afternoon"},{"start_at":"2026-12-12T16:15:00+10:00",'
        '"when":"quarter past four in the afternoon"}]}],"price":45.0}'
    ),
    tool_call_id="c1",
)
ASK = HumanMessage(content="Anything around 2pm on Saturday?")


@pytest.mark.parametrize(
    "reply",
    [
        "Sharp has half past three in the afternoon or quarter past four in the afternoon.",
        "I have 3:30 or 4:15 on Saturday, a haircut is $45.",
        "Nothing at 2pm, but 3:30 pm is free. It's forty-five Australian dollars.",
        "Two haircuts come to $90.",
        "Your appointment is 15:30, see you then.",
        "Shall I book it? It's quick, about 30 minutes.",
    ],
)
def test_supported_replies_are_not_flagged(reply: str) -> None:
    # Positive control: every reply but the duration one states something, so "nothing flagged"
    # means "checked and supported", never "nothing was read".
    assert bool(stated_claims(reply)) is ("30 minutes" not in reply)
    assert ungrounded_claims(reply, [ASK, AVAIL]) == []


@pytest.mark.parametrize("reply", ["3:30", "4:15", "half past three", "quarter past four"])
def test_bare_times_match_either_reading_of_the_slots(reply: str) -> None:
    # TC-010: no part of day, so 3:30 and half past three read as 03:30 or 15:30.
    sentence = f"Sharp has {reply} on Saturday."
    assert [c.text for c in stated_claims(sentence)] == [reply]
    assert ungrounded_claims(sentence, [AVAIL]) == []


@pytest.mark.parametrize(
    ("spoken", "minutes"),
    [
        ("quarter to ten", {9 * 60 + 45, 21 * 60 + 45}),
        ("half past three", {3 * 60 + 30, 15 * 60 + 30}),
        ("three thirty", {3 * 60 + 30, 15 * 60 + 30}),
        ("four o'clock", {4 * 60, 16 * 60}),
        ("quarter past twelve", {15, 12 * 60 + 15}),
        ("ten fifteen", {10 * 60 + 15, 22 * 60 + 15}),
        ("nine forty-five", {9 * 60 + 45, 21 * 60 + 45}),
        ("two oh five", {2 * 60 + 5, 14 * 60 + 5}),
    ],
)
def test_spoken_times_without_a_part_of_day_are_claims_with_both_readings(
    spoken: str, minutes: set[int]
) -> None:
    claims = stated_claims(f"Blade & Bone has {spoken}, book it?")
    assert [(c.kind, c.text, set(c.values)) for c in claims] == [("time", spoken, minutes)]
    # The same reading in evidence supports it, either half of the day.
    later = ToolMessage(content=f'{{"when": "{spoken}"}}', tool_call_id="w1")
    assert ungrounded_claims(f"I have {spoken}.", [later]) == []
    wrong = "eleven o'clock" if "eleven" not in spoken else "four o'clock"
    assert [c.text for c in ungrounded_claims(f"I have {wrong}.", [later])] == [wrong]


@pytest.mark.parametrize(
    "reply",
    [
        "That's for three people.",
        "They offer four services.",
        "It comes to two fifty dollars.",
        "Ten twenty-minute sessions are included.",
        "Book one or two seats.",
        "You have three thirty-minute slots left.",
    ],
)
def test_plain_numbers_are_never_spoken_times(reply: str) -> None:
    assert [c for c in stated_claims(reply) if c.kind == "time"] == []


def test_a_decimal_without_currency_is_not_a_time_and_with_one_is_a_price() -> None:
    # TC-013 / FR-008.
    assert stated_claims("It's 3.50 for parking.") == []
    for reply in ("It's $3.50 for parking.", "It's 3.50 dollars for parking."):
        claims = stated_claims(reply)
        assert [(c.kind, set(c.values)) for c in claims] == [("price", {3.5})]


@pytest.mark.parametrize(
    ("reply", "amount"),
    [
        ("A full colour is $1,200.", 1200.0),
        ("That's AED 1,200.50 all up.", 1200.5),
        ("It's 1,200 dollars.", 1200.0),
        ("Bridal package: $12,500.", 12500.0),
        ("Le soin est à €45,50.", 45.5),
        ("It's $1,20.", 1.2),
    ],
)
def test_thousands_separators_and_comma_decimals(reply: str, amount: float) -> None:
    assert [(c.kind, set(c.values)) for c in stated_claims(reply)] == [("price", {amount})]


@pytest.mark.parametrize(
    "code", ["GBP", "USD", "EUR", "NZD", "CAD", "SGD", "INR", "SAR", "CHF", "AED", "AUD"]
)
def test_every_currency_code_before_a_number_is_a_price(code: str) -> None:
    for reply in (f"It's {code} 45.", f"It's {code.lower()}45.", f"It's {code} 1,045.50."):
        claims = stated_claims(reply)
        assert [c.kind for c in claims] == ["price"], reply
        assert set(claims[0].values) <= {45.0, 1045.5}
    assert stated_claims("Caesar 45 is the address.") == []


def test_a_total_of_up_to_three_quoted_prices_is_supported() -> None:
    menu = ToolMessage(
        content='{"services":[{"name":"Cut","price":45},{"name":"Beard","price":25}]}',
        tool_call_id="m1",
    )
    for total in ("$70", "$90", "$115", "$95", "$135", "$75"):
        assert ungrounded_claims(f"All three come to {total}.", [menu]) == [], total
    # A third amount must be a quoted price too: a caller's "10th" three times is not $30.
    date = HumanMessage(content="Saturday the 10th please")
    assert [c.text for c in ungrounded_claims("That's $30.", [date, menu])] == ["$30"]
    # Four amounts are not a total the check accepts.
    assert [c.text for c in ungrounded_claims("That's $180.", [menu])] == ["$180"]
    assert [c.text for c in ungrounded_claims("That's $50.5.", [menu])] == ["$50.5"]


def test_an_utc_offset_is_not_a_clock_time() -> None:
    # AVAIL's instants carry "+10:00"; that must not support a reply's "10:00".
    assert [c.text for c in ungrounded_claims("I have 10:00 free.", [AVAIL])] == ["10:00"]


def test_a_minute_or_duration_never_supports_a_price() -> None:
    pricing = ToolMessage(
        content='{"service":"Cut","duration_minutes":30,"price":45.0,"currency":"AUD"}',
        tool_call_id="p1",
    )
    # 30 (minutes) + 45 = 75 and 15 (a slot minute) + 45 = 60 are not prices anyone quoted.
    for reply, price in (("That's $75 all up.", "$75"), ("That's $60.", "$60")):
        assert [c.text for c in ungrounded_claims(reply, [pricing, AVAIL])] == [price]
    assert ungrounded_claims("Two cuts are $90.", [pricing]) == []


def test_a_price_the_caller_named_is_supported() -> None:
    said = HumanMessage(content="My budget is 70 dollars")
    assert ungrounded_claims("I'll keep it under $70.", [said, AVAIL]) == []


@pytest.mark.parametrize(
    ("reply", "flagged"),
    [
        ("I can do 5pm on Saturday.", "5pm"),
        ("They also have quarter to six in the evening.", "quarter to six in the evening"),
        ("A haircut there is $60.", "$60"),
        ("It's sixty-five Australian dollars.", "sixty-five Australian dollars"),
        ("There's a gap at 11:00.", "11:00"),
    ],
)
def test_unsupported_claims_are_flagged(reply: str, flagged: str) -> None:
    claims = ungrounded_claims(reply, [ASK, AVAIL])
    assert [c.text for c in claims] == [flagged]


# --- through the real graph ------------------------------------------------------------------


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


class Scripted:
    def __init__(self, *replies: AIMessage) -> None:
        self.replies = list(replies)
        self.seen: list[list[Any]] = []

    def factory(self, tier: ModelTier, tools: list[Any]) -> Any:
        outer = self

        class _Model:
            async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
                outer.seen.append(list(messages))
                return (
                    outer.replies.pop(0) if outer.replies else AIMessage(content="Anything else?")
                )

        return _Model()


def _system_text(messages: list[Any]) -> str:
    system = messages[0]
    assert isinstance(system, SystemMessage)
    content = system.content
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in content if isinstance(b, dict))


def _config(thread: str) -> dict:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}


async def _first_turn(backend: StubBackend, model: Scripted, words: str, thread: str) -> Any:
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=model.factory)
    return await graph.ainvoke({"messages": [HumanMessage(content=words)]}, config=_config(thread))


@pytest.mark.parametrize("consented", [True, False])
async def test_card_reaches_the_model_only_with_flag_and_consent(
    flags: pytest.MonkeyPatch, consented: bool
) -> None:
    flags.setenv("CONCIERGE_CALLER_MEMORY_ENABLED", "true")
    backend = StubBackend()
    backend.set_data_consent(DataConsentKind.PREVIOUS_BOOKINGS, consented)
    model = Scripted(AIMessage(content="Same as last time at Sharp and Co.?"))
    await _first_turn(backend, model, "Book my usual", f"mem-{consented}")
    shown = _system_text(model.seen[0])
    # The stub seeds one completed visit to Sharp and Co. Barbers (``book_again_from_history``).
    assert (HEADER in shown) is consented
    assert ("Sharp and Co. Barbers" in shown) is consented


async def test_card_names_the_stub_visits_suburb_through_the_graph(
    flags: pytest.MonkeyPatch,
) -> None:
    flags.setenv("CONCIERGE_CALLER_MEMORY_ENABLED", "true")
    backend = StubBackend()
    backend.set_data_consent(DataConsentKind.PREVIOUS_BOOKINGS, True)
    model = Scripted(AIMessage(content="Same as last time?"))
    await _first_turn(backend, model, "Book my usual", "mem-suburb")
    card = _system_text(model.seen[0]).split(HEADER, 1)[1]
    assert "Sharp and Co. Barbers, Fortitude Valley" in card
    assert "loc_" not in card
    # The read's own output is unchanged: the label rides the record, never the tool result.
    bookings = await backend.my_bookings(USER, include_past=True)
    assert all("location_name" not in b.model_dump(mode="json") for b in bookings)


async def test_card_is_off_by_default(flags: pytest.MonkeyPatch) -> None:
    backend = StubBackend()
    backend.set_data_consent(DataConsentKind.PREVIOUS_BOOKINGS, True)
    model = Scripted(AIMessage(content="Hi"))
    await _first_turn(backend, model, "Book my usual", "mem-off")
    assert HEADER not in _system_text(model.seen[0])


async def test_ungrounded_reply_gets_one_corrective_pass(flags: pytest.MonkeyPatch) -> None:
    flags.setenv("CONCIERGE_REPLY_GROUNDING_ENABLED", "true")
    model = Scripted(
        AIMessage(content="Sharp has 4pm tomorrow for $55."),
        AIMessage(content="Let me check Sharp's free times for tomorrow."),
    )
    result = await _first_turn(StubBackend(), model, "Any haircut tomorrow?", "g-1")
    assert len(model.seen) == 2, "exactly one corrective pass"
    assert "4pm" in _system_text(model.seen[1]) and "$55" in _system_text(model.seen[1])
    final = result["messages"][-1]
    assert final.content == "Let me check Sharp's free times for tomorrow."
    assert final.additional_kwargs[GROUNDING_MARK] == {"flagged": ["4pm", "$55"], "remaining": []}


async def test_grounding_is_off_by_default(flags: pytest.MonkeyPatch) -> None:
    model = Scripted(AIMessage(content="Sharp has 4pm tomorrow for $55."))
    result = await _first_turn(StubBackend(), model, "Any haircut tomorrow?", "g-off")
    assert len(model.seen) == 1
    assert GROUNDING_MARK not in result["messages"][-1].additional_kwargs


class _ConsentBackend(StubBackend):
    """A backend whose consent read raises, hangs or can be revoked mid-test."""

    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode
        self.set_data_consent(DataConsentKind.PREVIOUS_BOOKINGS, True)

    async def my_bookings(self, *args: Any, **kwargs: Any) -> Any:
        if self.mode == "slow_history":
            import asyncio

            await asyncio.sleep(5)
        return await super().my_bookings(*args, **kwargs)

    async def data_consent(self, principal: Any, kind: DataConsentKind) -> bool:
        self.consent_reads = getattr(self, "consent_reads", 0) + 1
        if self.mode == "raise":
            raise RuntimeError("consent service down")
        if self.mode == "hang":
            import asyncio

            await asyncio.sleep(5)
        return await super().data_consent(principal, kind)


@pytest.mark.parametrize("mode", ["raise", "hang", "slow_history"])
async def test_a_failed_or_slow_memory_read_means_no_card_and_a_normal_turn(
    flags: pytest.MonkeyPatch, mode: str
) -> None:
    flags.setenv("CONCIERGE_CALLER_MEMORY_ENABLED", "true")
    flags.setattr(graph_module, "CARD_READ_TIMEOUT_SECONDS", 0.05)
    model = Scripted(AIMessage(content="What would you like to book?"))
    backend = _ConsentBackend(mode)
    result = await _first_turn(backend, model, "Book my usual", f"mem-{mode}")
    assert backend.consent_reads == 1  # the read was reached, not skipped
    assert HEADER not in _system_text(model.seen[0])
    assert len(model.seen) == 1
    assert result["messages"][-1].content == "What would you like to book?"


async def test_revoked_consent_drops_the_card_once_the_cache_expires(
    flags: pytest.MonkeyPatch,
) -> None:
    flags.setenv("CONCIERGE_CALLER_MEMORY_ENABLED", "true")
    backend = StubBackend()
    backend.set_data_consent(DataConsentKind.PREVIOUS_BOOKINGS, True)
    model = Scripted()
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=model.factory)
    say = {"messages": [HumanMessage(content="hi")]}
    await graph.ainvoke(say, config=_config("rev-1"))
    assert HEADER in _system_text(model.seen[-1])
    backend.set_data_consent(DataConsentKind.PREVIOUS_BOOKINGS, False)
    # Inside the reuse window the card may still show; it is bounded by CARD_TTL_SECONDS (FR-005).
    assert graph_module.CARD_TTL_SECONDS <= 60
    flags.setattr(graph_module, "CARD_TTL_SECONDS", 0.0)
    await graph.ainvoke(say, config=_config("rev-1"))
    assert HEADER not in _system_text(model.seen[-1])


async def test_a_repeated_bad_claim_still_gets_only_one_redraft(flags: pytest.MonkeyPatch) -> None:
    flags.setenv("CONCIERGE_REPLY_GROUNDING_ENABLED", "true")
    model = Scripted(AIMessage(content="Sharp has 4pm."), AIMessage(content="Sharp has 4pm, yes."))
    result = await _first_turn(StubBackend(), model, "Any haircut tomorrow?", "g-rep")
    assert len(model.seen) == 2
    assert result["messages"][-1].content == "Sharp has 4pm, yes."
    assert result["messages"][-1].additional_kwargs[GROUNDING_MARK] == {
        "flagged": ["4pm"],
        "remaining": ["4pm"],
    }


async def test_a_reply_with_no_time_or_price_costs_no_extra_call(
    flags: pytest.MonkeyPatch,
) -> None:
    flags.setenv("CONCIERGE_REPLY_GROUNDING_ENABLED", "true")
    model = Scripted(AIMessage(content="Which service would you like?"))
    result = await _first_turn(StubBackend(), model, "Book me in", "g-none")
    assert len(model.seen) == 1
    assert GROUNDING_MARK not in result["messages"][-1].additional_kwargs


async def test_the_http_backend_reads_the_rows_location_label_for_the_card() -> None:
    import httpx

    from concierge.tools.backend_http import MY_APPOINTMENTS_PATH, HttpBackend, HttpxTransport

    row = {
        "id": "appt-1",
        "booking_ref": "SQ_1",
        "status": 4,
        "start_at": "2026-12-04T05:00:00Z",
        "end_at": "2026-12-04T05:45:00Z",
        "business": {"id": "biz_a", "name": "Sharp and Co. Barbers"},
        "services": [{"service_id": "s1", "name": "Men's Haircut"}],
        "location_id": "loc_a",
        "timezone": "Australia/Brisbane",
        # Go's appointmentVenueResponse: the label is `name`; the id never reaches the card.
        "location": {"id": "loc_a", "name": " Fortitude Valley ", "city": "Brisbane"},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == MY_APPOINTMENTS_PATH:
            return httpx.Response(200, json=[row, {**row, "booking_ref": "SQ_2", "location": {}}])
        return httpx.Response(404, json={"error": "not found"})

    transport = HttpxTransport(
        session_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    backend = HttpBackend(base_url="http://be.test", transport=transport)
    caller = Principal(user_id="u1", access_token="t")
    first, second = await backend.my_bookings(caller, include_past=True)
    assert (first.location_name, second.location_name) == ("Fortitude Valley", None)
    assert "location_name" not in first.model_dump(mode="json")


# --- D13: a plain yes to the usual the card offered is the caller's pick ----------------------
#
# Owner, 2026-12-11: when the concierge offers the caller's usual from the card and the caller
# answers a plain yes, that yes picks what was offered for the hold guard. Only the guard moves:
# the readback and the explicit yes in ``confirm`` still decide (ADR-0008), a time still has to
# be the caller's, and with no offer (history alone) or memory off nothing changes.

D13_NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
D13_SLOT = datetime(2026, 7, 17, 15, 0, tzinfo=UTC)
MENS = "Men's Haircut"
BEARD = "Haircut & Beard Trim"
OFFER = f"Your usual {MENS} at Sharp and Co. Barbers, Fortitude Valley?"


def _d13_hold(**args: Any) -> dict:
    return {
        "name": "hold_create_booking",
        "args": {
            "business_id": "biz_salon_1",
            "location_id": "loc_bne_valley",
            "service": MENS,
            "staff_name": "Marcus",
            "start_at": D13_SLOT.isoformat(),
            **args,
        },
        "id": "call_hold",
        "type": "tool_call",
    }


def _d13_thread(offer: str | None, answer: str, asked: str = "a haircut at 3pm") -> list[Any]:
    """The caller asked for a haircut at 3pm; the venue was found and its two-haircut menu read,
    so "haircut" alone picks neither; the concierge offered ``offer``; the caller said ``answer``."""
    reads = AIMessage(
        content="",
        tool_calls=[
            {"name": "search_providers", "args": {"query": "haircut"}, "id": "call_search"},
            {
                "name": "get_service_pricing",
                "args": {"business_id": "biz_salon_1"},
                "id": "call_menu",
            },
        ],
    )
    search = ToolMessage(
        content=json.dumps(
            {
                "providers": [
                    {
                        "business_id": "biz_salon_1",
                        "location_id": "loc_bne_valley",
                        "name": "Sharp and Co. Barbers",
                    },
                    {
                        "business_id": "biz_salon_2",
                        "location_id": "loc_bne_westend",
                        "name": "QuickClips Express",
                    },
                ]
            }
        ),
        name="search_providers",
        tool_call_id="call_search",
    )
    menu = ToolMessage(
        content=json.dumps(
            [
                {"service": MENS, "duration_minutes": 45, "price": 65.0, "currency": "AUD"},
                {"service": BEARD, "duration_minutes": 60, "price": 90.0, "currency": "AUD"},
            ]
        ),
        name="get_service_pricing",
        tool_call_id="call_menu",
    )
    thread: list[Any] = [HumanMessage(content=asked), reads, search, menu]
    if offer is not None:
        thread.append(AIMessage(content=offer))
    thread.append(HumanMessage(content=answer))
    return thread


async def _d13_run(
    flags: pytest.MonkeyPatch,
    thread: list[Any],
    call: dict,
    *,
    memory: bool = True,
    consent: bool = True,
    name: str = "d13",
) -> tuple[Any, Any, StubBackend, Scripted]:
    if memory:
        flags.setenv("CONCIERGE_CALLER_MEMORY_ENABLED", "true")
    backend = StubBackend(now=D13_NOW)
    backend.set_data_consent(DataConsentKind.PREVIOUS_BOOKINGS, consent)
    model = Scripted(AIMessage(content="", tool_calls=[call]))
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=model.factory)
    result = await graph.ainvoke(
        {"messages": thread, "pending_confirmation": None}, config=_config(name)
    )
    return graph, result, backend, model


def _d13_refusal(result: Any) -> str | None:
    return next(
        (
            str(m.content)
            for m in result["messages"]
            if isinstance(m, ToolMessage) and m.tool_call_id == "call_hold"
        ),
        None,
    )


def _committed(backend: StubBackend) -> list[str]:
    return [k for k in backend._committed if not k.startswith("seed:")]


async def test_d13_a_plain_yes_to_the_offered_usual_holds_and_still_needs_the_confirm_yes(
    flags: pytest.MonkeyPatch,
) -> None:
    graph, result, backend, model = await _d13_run(
        flags, _d13_thread(OFFER, "Yes, that's perfect."), _d13_hold(), name="d13-yes"
    )
    # The card was on this turn (condition 1), and it named the usual that was offered.
    assert "Usual: Men's Haircut at Sharp and Co. Barbers, Fortitude Valley" in _system_text(
        model.seen[0]
    )
    assert _d13_refusal(result) is None, "a yes to the offered usual is the caller's pick"
    assert "__interrupt__" in result, "the hold goes to the confirm interrupt"
    assert len(backend._holds) == 1
    assert result["pending_confirmation"]["service"] == MENS
    assert _committed(backend) == [], "nothing commits before the explicit confirm yes"

    # An unclear answer at the gate commits nothing; only the explicit yes does (ADR-0008).
    unclear = await graph.ainvoke(Command(resume="hmm, maybe"), config=_config("d13-yes"))
    assert "__interrupt__" in unclear and _committed(backend) == []
    await graph.ainvoke(Command(resume="yes"), config=_config("d13-yes"))
    assert len(_committed(backend)) == 1


@pytest.mark.parametrize("answer", ["yes", "yeah, that's perfect", "Yes please"])
async def test_d13_each_plain_yes_counts(flags: pytest.MonkeyPatch, answer: str) -> None:
    _, result, _, _ = await _d13_run(
        flags, _d13_thread(OFFER, answer), _d13_hold(), name=f"d13-{answer}"
    )
    assert _d13_refusal(result) is None and "__interrupt__" in result


@pytest.mark.parametrize(
    "offer",
    [
        None,  # the model holds straight from the card: history alone
        "Which haircut would you like, and at what time?",
        "Sharp and Co. Barbers has 3pm free.",  # the venue, never the service
        f"Your usual {MENS}?",  # the service, never the venue
        f"Your usual {MENS} at Sharp and Co. Barbers, or the {BEARD}?",  # a choice, not an offer
    ],
)
async def test_d13_no_offer_of_the_usual_is_refused_as_today(
    flags: pytest.MonkeyPatch, offer: str | None
) -> None:
    _, result, backend, _ = await _d13_run(
        flags, _d13_thread(offer, "yes"), _d13_hold(), name=f"d13-no-offer-{offer}"
    )
    refusal = _d13_refusal(result)
    assert refusal is not None and "service" in refusal
    assert "__interrupt__" not in result and backend._holds == {}


@pytest.mark.parametrize(
    ("answer", "service"),
    [
        ("yes but at Paddington", MENS),
        ("Yes, at the Paddington one", MENS),
        ("yes, the beard trim one", MENS),
        ("yes", BEARD),  # a yes to the usual never picks another service
        ("Yes please, but the Paddington one, go ahead", MENS),
    ],
)
async def test_d13_a_yes_that_names_another_value_never_picks_the_card(
    flags: pytest.MonkeyPatch, answer: str, service: str
) -> None:
    _, result, backend, _ = await _d13_run(
        flags,
        _d13_thread(OFFER, answer),
        _d13_hold(service=service),
        name=f"d13-other-{answer}-{service}",
    )
    refusal = _d13_refusal(result)
    assert refusal is not None and "service" in refusal
    assert backend._holds == {}


async def test_d13_a_yes_to_the_usual_at_another_venue_picks_nothing(
    flags: pytest.MonkeyPatch,
) -> None:
    # No service word at all, so only the yes to the offer could pick one: at the card's venue
    # it does, at any other venue it does not.
    thread = _d13_thread(OFFER, "yes", asked="book me in at 3pm")
    _, result, backend, _ = await _d13_run(
        flags,
        thread,
        _d13_hold(business_id="biz_salon_2", location_id="loc_bne_westend"),
        name="d13-venue-other",
    )
    refusal = _d13_refusal(result)
    assert refusal is not None and "service" in refusal and backend._holds == {}
    _, result, _, _ = await _d13_run(flags, thread, _d13_hold(), name="d13-venue-same")
    assert _d13_refusal(result) is None and "__interrupt__" in result


@pytest.mark.parametrize(("memory", "consent"), [(False, True), (True, False)])
async def test_d13_memory_off_or_no_consent_is_refused_as_today(
    flags: pytest.MonkeyPatch, memory: bool, consent: bool
) -> None:
    _, result, backend, _ = await _d13_run(
        flags,
        _d13_thread(OFFER, "yes"),
        _d13_hold(),
        memory=memory,
        consent=consent,
        name=f"d13-off-{memory}-{consent}",
    )
    refusal = _d13_refusal(result)
    assert refusal is not None and "service" in refusal
    assert backend._holds == {}


async def test_d13_never_picks_a_time(flags: pytest.MonkeyPatch) -> None:
    """The yes picks the offered service, never a time: a time nobody named is refused, and the
    refusal names only the time."""
    thread = _d13_thread(OFFER, "yes", asked="a haircut on Friday")
    _, result, backend, _ = await _d13_run(flags, thread, _d13_hold(), name="d13-time")
    refusal = _d13_refusal(result)
    assert refusal is not None and backend._holds == {}
    assert refusal.startswith("Not held: the time in this proposal")
