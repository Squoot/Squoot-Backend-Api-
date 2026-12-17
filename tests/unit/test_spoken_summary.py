"""The hold summary is SPOKEN to the caller, so it must read as a question a person would ask.

The summary is authored by the backend (``tools/backend.py``'s ``_summarize``) from the hold
itself, and the voice stage speaks it verbatim (``transport/rtvi.py``'s ``push_confirm``). That is
deliberate: the words the caller consents to are exactly the words that commit (INV-005/ADR-0008).

It follows that this string is not a UI label. On the 2026-08-25 12:20 call it was one — the
caller heard "Book Men's Haircut with Devon on Friday 28 August at 4:00 PM", an imperative,
title-cased card caption read out by a text-to-speech voice, twice in the same call. Their words:
"It's not a question the issue. It should be more conversational."
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest

from concierge.tools.backend import (
    HoldAction,
    StubBackend,
    _spoken_price,
    _spoken_time,
    _summarize,
)
from concierge.tools.principal import Principal

USER = Principal(user_id="u1")
BRISBANE = "Australia/Brisbane"
TZ = ZoneInfo(BRISBANE)


def _create(**over: object) -> str:
    kwargs: dict[str, object] = {
        "zone": BRISBANE,
        "service": "Men's Haircut",
        "staff_name": "Devon",
        "start_at": datetime(2026, 8, 28, 16, 0, tzinfo=TZ),
        "booking_ref": None,
        "preferred_from": None,
        "preferred_until": None,
        "price": 65.0,
        "currency": "AUD",
        "business_name": "Sharp and Co. Barbers",
    }
    kwargs.update(over)
    return _summarize(HoldAction.CREATE, **kwargs)  # type: ignore[arg-type]


def test_the_create_summary_is_the_sentence_the_caller_heard_go_wrong() -> None:
    """The exact regression: verbatim wording from the 2026-08-25 call, now conversational."""
    assert _create() == (
        "Shall I book a Men's Haircut with Devon at Sharp and Co. Barbers "
        "on Friday the twenty-eighth at four, sixty-five Australian dollars?"
    )


@pytest.mark.parametrize(
    "action, expected",
    [
        (
            HoldAction.RESCHEDULE,
            "Shall I move your Men's Haircut to Friday the twenty-eighth at four?",
        ),
        (HoldAction.CANCEL, "Shall I cancel your Men's Haircut?"),
    ],
)
def test_every_action_asks_rather_than_commands(action: HoldAction, expected: str) -> None:
    """Not just booking: a reschedule and a cancel are read out to the caller too."""
    assert (
        _summarize(
            action,
            zone=BRISBANE,
            service="Men's Haircut",
            staff_name=None,
            start_at=datetime(2026, 8, 28, 16, 0, tzinfo=TZ),
            booking_ref="SQ_0001",
            preferred_from=None,
            preferred_until=None,
        )
        == expected
    )


def test_the_waitlist_summary_asks_too() -> None:
    assert _summarize(
        HoldAction.JOIN_WAITLIST,
        zone=BRISBANE,
        service="Men's Haircut",
        staff_name=None,
        start_at=None,
        booking_ref=None,
        preferred_from=datetime(2026, 8, 26, 9, 0, tzinfo=TZ),
        preferred_until=datetime(2026, 8, 28, 16, 0, tzinfo=TZ),
    ) == (
        "Shall I put you on the waitlist for a Men's Haircut "
        "between Wednesday the twenty-sixth and Friday the twenty-eighth?"
    )


def test_a_booking_reference_is_never_spoken() -> None:
    """ "Cancel booking SQ_0001" — a caller cannot act on an internal id read aloud."""
    spoken = _summarize(
        HoldAction.CANCEL,
        zone=BRISBANE,
        service="Men's Haircut",
        staff_name=None,
        start_at=None,
        booking_ref="SQ_0001",
        preferred_from=None,
        preferred_until=None,
    )
    assert "SQ_0001" not in spoken


def test_no_summary_reads_out_a_clock_face() -> None:
    """ "4:00 PM" is how a screen writes a time, not how a voice says one."""
    for summary in (_create(), _create(start_at=datetime(2026, 8, 28, 9, 30, tzinfo=TZ))):
        assert not re.search(r"\d{1,2}:\d{2}", summary), f"digit clock time in {summary!r}"
        assert "AM" not in summary and "PM" not in summary


def test_no_summary_opens_with_an_imperative_verb() -> None:
    """The card caption opened "Book ...", which is an instruction to a button, not a question."""
    for summary in (
        _create(),
        _summarize(
            HoldAction.CANCEL,
            zone=BRISBANE,
            service="Men's Haircut",
            staff_name=None,
            start_at=None,
            booking_ref="SQ_0001",
            preferred_from=None,
            preferred_until=None,
        ),
    ):
        assert summary.startswith("Shall I ")
        assert summary.endswith("?")


def test_the_summary_still_spells_out_what_is_being_agreed_to() -> None:
    """Conversational must not mean vaguer: consent needs the specifics said out loud.

    This is the property the old imperative string DID satisfy, and the one a friendlier rewrite
    could quietly lose — a "Shall I go ahead?" that names nothing is exactly the 2026-08-25
    waitlist incident.
    """
    summary = _create()
    for detail in (
        "Men's Haircut",
        "Devon",
        "Sharp and Co. Barbers",
        "Friday",
        "twenty-eighth",
        "at four,",  # inside business hours the part of the day goes without saying
    ):
        assert detail in summary, f"the caller must hear {detail!r}"
    assert "sixty-five Australian dollars" in summary


def test_the_price_is_named_only_when_the_hold_carries_one() -> None:
    """Never invent a price; never read a bare number either."""
    assert "dollars" not in _create(price=None, currency=None)
    assert _spoken_price(65.0, "AUD") == "sixty-five Australian dollars"
    # An unknown currency falls back to its code rather than a guessed name.
    assert _spoken_price(65.0, "XYZ") == "sixty-five XYZ"


@pytest.mark.parametrize(
    "code, spoken",
    [
        ("GBP", "forty-five pounds"),
        ("gbp", "forty-five pounds"),
        ("EUR", "forty-five euros"),
        ("CAD", "forty-five Canadian dollars"),
        ("SGD", "forty-five Singapore dollars"),
    ],
)
def test_every_marketplace_currency_is_spoken_by_name(code: str, spoken: str) -> None:
    """2026-10-09, Old Town Barbers Shoreditch: the caller heard "forty-five GBP". Only AUD, USD
    and NZD had names, so a London price fell back to its code."""
    assert _spoken_price(45.0, code) == spoken


def test_a_london_booking_is_read_back_in_pounds() -> None:
    """The readback the caller consents to, as it went wrong on the 2026-10-09 call."""
    london = ZoneInfo("Europe/London")
    summary = _create(
        zone="Europe/London",
        start_at=datetime(2026, 10, 14, 9, 15, tzinfo=london),
        price=45.0,
        currency="GBP",
        business_name="Old Town Barbers Shoreditch",
    )
    assert summary.endswith(", forty-five pounds?"), summary
    assert "GBP" not in summary


@pytest.mark.parametrize(
    "hour, minute, expected",
    [
        (16, 0, "four in the afternoon"),
        (9, 0, "nine in the morning"),
        (19, 0, "seven in the evening"),
        (9, 30, "half past nine in the morning"),
        (16, 15, "quarter past four in the afternoon"),
        (17, 45, "quarter to six in the afternoon"),
        (12, 0, "midday"),
        (0, 0, "midnight"),
    ],
)
def test_times_are_spoken_the_way_people_say_them(hour: int, minute: int, expected: str) -> None:
    assert _spoken_time(datetime(2026, 8, 28, hour, minute, tzinfo=TZ)) == expected


async def test_a_real_hold_carries_the_spoken_summary_end_to_end() -> None:
    """Through the real backend, not the formatter alone: the price is looked up, not passed in."""
    backend = StubBackend(now=datetime(2026, 8, 21, 9, 0, tzinfo=UTC))
    hold = await backend.create_hold(
        USER,
        HoldAction.CREATE,
        business_id="biz_salon_1",
        service="Men's Haircut",
        staff_name="Devon",
        start_at=datetime(2026, 8, 28, 16, 0),
        location_id="loc_bne_valley",
    )
    assert hold.summary == (
        "Shall I book a Men's Haircut with Devon at Sharp and Co. Barbers "
        "on Friday the twenty-eighth at four, sixty-five Australian dollars?"
    )
    # The name is resolved by the BACKEND from `business_id` — it was never passed in above.
    assert hold.business_name == "Sharp and Co. Barbers"


# --- naming the business (2026-08-26 call) ----------------------------------------------------


def test_the_summary_names_the_business_the_caller_is_agreeing_to() -> None:
    """The 2026-08-26 regression: the caller consented without hearing WHERE.

    They were read "a Men's Haircut with Marcus on Saturday the twenty-ninth at nine in the
    morning, sixty-five Australian dollars" and had to ask afterwards: "But you said men's
    haircut, not, uh, Sharpe & Co. Barbers." Where a booking IS is its most identifying detail,
    and consent that omits it is consent to the wrong shape of thing.
    """
    assert "at Sharp and Co. Barbers" in _create()


def test_the_business_name_does_not_turn_the_question_into_a_statement() -> None:
    """Naming the shop must not cost the sentence its question mark.

    The name renders mid-sentence for this reason: appended as a trailing clause it would land
    after the "?" and reopen the 2026-08-25 card-caption defect this module exists to hold shut.
    """
    summary = _create()
    assert summary.startswith("Shall I ")
    assert summary.endswith("?")
    assert "dollars?" in summary, "the price must still be the final detail before the question"


def test_a_hold_with_no_known_business_still_reads_as_a_question() -> None:
    """An unrecognised or absent business degrades to the older wording, never to a broken one.

    A cancel hold names no business at all, and the real backend may return an id this stub has
    never seen. Neither may produce "at None" or drop the question mark.
    """
    summary = _create(business_name=None)
    assert "None" not in summary
    assert summary.endswith("?")
    # "at" still legitimately appears in the time ("at four in the afternoon"), so assert on the
    # slot the name would have filled: between the staff member and the day.
    assert "with Devon on Friday" in summary, f"a dangling 'at' was left behind: {summary!r}"


async def test_the_committed_booking_records_where_it_was_booked() -> None:
    """The confirmation is spoken from the committed record, so the record must carry the name.

    The caller queried the shop name AFTER the commit ("you said men's haircut, not Sharp & Co."),
    so the post-commit reply needs the name as much as the gate does — and taking it from the
    booking rather than the model's memory is what makes it trustworthy.
    """
    backend = StubBackend(now=datetime(2026, 8, 21, 9, 0, tzinfo=UTC))
    hold = await backend.create_hold(
        USER,
        HoldAction.CREATE,
        business_id="biz_salon_3",
        service="Men's Haircut",
        staff_name="Any stylist",
        start_at=datetime(2026, 8, 28, 16, 0),
    )
    assert "at Newstead Barber Co." in hold.summary
    booking = await backend.confirm_hold(USER, hold.hold_id, "idem-name-1")
    assert booking.business_name == "Newstead Barber Co."


async def test_the_name_read_back_is_the_name_the_caller_was_offered() -> None:
    """Search and the readback must agree — one map, so they cannot drift.

    If `search_providers` said "Newstead Barber Co." and the gate said something else, the caller
    would be consenting to a shop they did not pick.
    """
    backend = StubBackend(now=datetime(2026, 8, 21, 9, 0, tzinfo=UTC))
    offered = {p.business_id: p.name for p in await backend.search_providers(USER, "", None)}
    for business_id, name in offered.items():
        hold = await backend.create_hold(
            USER,
            HoldAction.CREATE,
            business_id=business_id,
            service="Men's Haircut",
            staff_name="Any stylist",
            start_at=datetime(2026, 8, 28, 16, 0),
            location_id="loc_bne_valley" if business_id == "biz_salon_1" else None,
        )
        assert f"at {name}" in hold.summary, f"{business_id} was offered as {name!r}"


def test_the_spoken_name_carries_no_ampersand() -> None:
    """ "&" is read aloud as "ampersand" by the TTS voice, so the canonical name spells it out."""
    for name in StubBackend._BUSINESSES.values():
        assert "&" not in name, f"{name!r} would be spoken with an 'ampersand'"
