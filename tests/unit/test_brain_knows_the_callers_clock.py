"""The brain's own clock, which is a different problem from the realtime agent's.

Session 95681185 (15 Sep 2026), recorded after the voice preload already seeded the date: the
caller asked for "Friday around two", and the concierge answered

    "I can't safely check that yet because I don't have a timezone for West End.
     Please tell me the timezone to use."

The preload fix was working. It seeds the REALTIME agent, and the realtime agent delegates to the
brain — a SEPARATE model, with its own context, that cannot see that preload. Asked to resolve a
date, the brain called ``current_date`` the only way its prompt described for a caller still
searching: with ``area="West End"``. ``HttpBackend.area_timezone`` raises unconditionally (squoot_be
has no geocoding route), so the refusal came back as tool text and was spoken to the caller.

Passing NOTHING would have resolved UTC — not a failure, but a day out for a caller near midnight,
and silent about it. So the caller's own zone now travels out-of-band to the brain exactly as their
position does, and sits in ``current_date``'s precedence between the search area and UTC.

The tests below pin the rules that prevent a recurrence: the zone REACHES the brain, it is USED
when no business is chosen, it never DISPLACES a business location, and the prompt no longer sends
a place name down the branch that raises.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

from concierge.config import TIMEZONE_CONFIG_KEY
from concierge.tools import capabilities
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal


def _principal() -> Principal:
    return Principal(user_id="u1", businesses=(), access_token="t")


class _Backend:
    """Enough backend to resolve a date, and nothing more.

    ``area_timezone`` raises exactly as the real ``HttpBackend`` does — that raise IS the incident,
    so a fake that quietly answered would be testing a world this code does not run in.
    """

    def __init__(self, profile_zone: str | None = None) -> None:
        self._profile_zone = profile_zone

    async def location_timezone(self, location_id: str, business_id: str | None = None) -> str:
        return "Asia/Dubai"

    async def area_timezone(self, area: str) -> str:
        from concierge.tools.backend import BackendError

        raise BackendError("this backend cannot resolve a timezone from a place name")

    async def caller_timezone(self, principal: Principal) -> str | None:
        return self._profile_zone


class TestTheCallersZoneResolvesTheDate:
    def test_with_no_business_chosen_the_date_is_the_callers_own(self) -> None:
        """The incident in one assertion: before this, the only answer here was UTC."""
        result = asyncio.run(
            capabilities.current_date(
                _principal(),
                _Backend(),  # type: ignore[arg-type]
                None,
                None,
                caller_timezone="Australia/Brisbane",
                now=datetime(2026, 9, 15, 23, 30, tzinfo=UTC),
            )
        )
        assert result["timezone"] == "Australia/Brisbane"
        assert result["timezone_source"] == "caller"
        # 23:30 UTC is already 09:30 the NEXT day in Brisbane. A UTC answer would have named
        # Tuesday to a caller for whom it is Wednesday.
        assert result["date"] == "2026-09-16"
        assert result["weekday"] == "Wednesday"

    def test_a_business_location_still_outranks_the_caller(self) -> None:
        """A booking is made against the business's clock. Seeding the caller's must not change
        which zone governs a hold."""
        result = asyncio.run(
            capabilities.current_date(
                _principal(),
                _Backend(),  # type: ignore[arg-type]
                "loc_1",
                None,
                caller_timezone="Australia/Brisbane",
                now=datetime(2026, 9, 15, 12, 0, tzinfo=UTC),
            )
        )
        assert result["timezone"] == "Asia/Dubai"
        assert result["timezone_source"] == "location"

    def test_no_caller_zone_still_degrades_to_utc_and_says_so(self) -> None:
        """An unknown zone must stay visibly unknown. Labelling UTC as the caller's own would hide
        exactly the uncertainty the caller needs stated."""
        result = asyncio.run(
            capabilities.current_date(
                _principal(),
                _Backend(),  # type: ignore[arg-type]
                None,
                None,
                now=datetime(2026, 9, 15, 12, 0, tzinfo=UTC),
            )
        )
        assert result["timezone"] == "UTC"
        assert result["timezone_source"] == "none_established"


class TestTheZoneReachesTheBrainOutOfBand:
    """It travels in ``configurable``, never in the message history — the model must not be able to
    talk itself into a different timezone any more than into a different identity."""

    @staticmethod
    def _tool(backend: Any) -> Any:
        from concierge.tools import build_tools

        return next(t for t in build_tools(backend) if t.name == "current_date")

    @staticmethod
    def _call(tool: Any, configurable: dict[str, Any]) -> Any:
        return asyncio.run(tool.ainvoke({}, config={"configurable": configurable}))

    def test_the_asserted_zone_is_read_from_the_config(self) -> None:
        result = self._call(
            self._tool(_Backend()),
            {PRINCIPAL_CONFIG_KEY: _principal(), TIMEZONE_CONFIG_KEY: "Pacific/Auckland"},
        )
        assert result["timezone"] == "Pacific/Auckland"
        assert result["timezone_source"] == "caller"

    def test_the_device_zone_beats_the_profile_one(self) -> None:
        """The device says where the caller IS, and the app renders their calendar in that zone.
        A stale or ``UTC`` profile zone must not override it: a "5 pm" event written on a UTC
        profile clock shows at 4 am in Sydney. A zone picks a wall clock and gates nothing, so the
        unsigned header is safe to prefer."""
        result = self._call(
            self._tool(_Backend(profile_zone="UTC")),
            {PRINCIPAL_CONFIG_KEY: _principal(), TIMEZONE_CONFIG_KEY: "Australia/Sydney"},
        )
        assert result["timezone"] == "Australia/Sydney"

    def test_the_profile_zone_fills_in_when_the_device_sent_none(self) -> None:
        result = self._call(
            self._tool(_Backend(profile_zone="Australia/Brisbane")),
            {PRINCIPAL_CONFIG_KEY: _principal()},
        )
        assert result["timezone"] == "Australia/Brisbane"

    def test_an_unusable_device_zone_falls_back_to_the_profile(self) -> None:
        result = self._call(
            self._tool(_Backend(profile_zone="Australia/Brisbane")),
            {PRINCIPAL_CONFIG_KEY: _principal(), TIMEZONE_CONFIG_KEY: "Mars/Olympus"},
        )
        assert result["timezone"] == "Australia/Brisbane"


class TestTheBridgeCarriesTheZone:
    def test_the_zone_rides_a_header_to_the_brain(self) -> None:
        """The realtime agent's own preload cannot help the brain — different model, different
        context. Without this header the brain has no zone at all."""
        import inspect

        from concierge.transport.bridge import BrainBridge

        assert "X-Timezone" in inspect.getsource(BrainBridge.iter_turn)
        assert "caller_timezone" in inspect.signature(BrainBridge.iter_turn).parameters


class TestThePromptStopsSendingPlaceNames:
    """``area`` is why the recorded call failed: the prompt told the model to pass the place it was
    searching, and that branch raises. The rule must now say to pass nothing."""

    @staticmethod
    def _rule() -> str:
        from concierge.brain.prompt_rules import RULES

        return next(r.text for r in RULES if r.id == "grounding.resolve-dates-with-current-date")

    def test_the_rule_says_to_call_it_with_no_arguments_while_searching(self) -> None:
        assert "NO arguments" in self._rule()

    def test_the_rule_forbids_passing_a_place_name_as_area(self) -> None:
        assert "NO arguments (never `area`)" in self._rule()

    def test_the_rule_forbids_asking_the_caller_for_a_timezone(self) -> None:
        """What the caller actually heard. Asking is never the answer: a zone always resolves."""
        assert "Never ask the caller for a timezone" in self._rule()

    def test_the_rule_still_requires_the_business_location_before_a_hold(self) -> None:
        rule = self._rule()
        assert "BEFORE" in rule
        assert "hold_" in rule

    def test_the_rule_lets_other_tools_run_alongside_it(self) -> None:
        """ "FIRST" put a model round of its own in front of every relative date; what matters is
        only that its answer is in hand before a date is used."""
        rule = self._rule()
        assert "call `current_date` FIRST" not in rule
        assert "before you use" in rule
        assert "SAME turn" in rule

    def test_the_tool_says_the_same(self) -> None:
        from concierge.tools import build_tools
        from concierge.tools.backend import StubBackend

        text = {t.name: t.description for t in build_tools(StubBackend())}["current_date"]
        assert "Call this FIRST" not in text
        assert "before you use" in text and "alongside" in text


def test_the_location_date_check_shares_the_availability_turn() -> None:
    # Eval at 5b270f5: the location-scoped `current_date` re-call took a model round of its own
    # after `get_availability` in 9 of 12 runs (2 of 9 before), about +1.8 s per booking.
    from concierge.brain.prompt_rules import rule_by_id

    text = rule_by_id("grounding.resolve-dates-with-current-date").text
    assert "in the SAME turn as that place's `get_availability`" in text
