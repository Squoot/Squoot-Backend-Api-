"""Free slots are READ from the booking system, never invented — and never falsely absent.

Recorded call, 15 Sep 2026. The caller picked a barber, asked for Friday, and the conversation
had nowhere to go: ``get_availability`` raised "the backend exposes no client-facing availability
route". That refusal was filed as a missing backend capability (Orkateq/squoot#1132).

It was wrong. Three public routes had been there all along — profile, service-staff, and
staff availability — registered beside each other with ``OptionalAuthenticate``
(squoot_be ``internal/business/handler.go``). What was actually missing was ONE ROW PER
(staff, service) in the seed: squoot_be derives a location's bookable menu from
``staff_services ⋈ staff_locations ⋈ prices`` and that table shipped empty, so every business
published with an empty service menu and truthfully refused every question asked about it. The
symptom read exactly like an absent route.

The same mistake sat one layer down in ``location_timezone``, filed as #1133: it put a LOCATION
id into a route keyed by BUSINESS, which 404'd for every business whose two ids differ — which is
every business in the seed. The route was there; the id being sent was the wrong one.

So these tests pin the shape of the answer AND the shape of the refusals, because the failure
mode both times was a truthful "nothing" that a model reads as a fact about the world.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

import pytest

from concierge.tools.backend import BackendError
from concierge.tools.backend_http import (
    HttpBackend,
    _parse_service_staff,
    _parse_slots,
    _resolve_service_id,
)
from concierge.tools.principal import Principal

BUSINESS = "biz_1"
LOCATION = "loc_1"
SERVICE_ID = "svc_1"


def _profile() -> dict[str, Any]:
    return {
        "business": {"id": BUSINESS, "name": "New Farm Barbers", "currency": "AUD"},
        "location": {"id": LOCATION, "timezone": "Australia/Brisbane", "city": "Brisbane"},
        "services": [
            {"id": SERVICE_ID, "name": "Mens Cut", "price": 35, "duration_minutes": 30},
            {"id": "svc_2", "name": "Beard Trim", "price": 25, "duration_minutes": 20},
        ],
    }


def _backend_returning(responses: dict[str, Any], calls: list[str] | None = None) -> HttpBackend:
    """An ``HttpBackend`` whose transport is replaced by a lookup over path fragments."""

    async def _get(_tool: str, path: str, _principal: Any, **params: Any) -> Any:
        if calls is not None:
            calls.append(path)
        # Longest fragment first: "/services/" and "availability" both appear in more than one
        # real path, and a fixture that dispatched on the first loose match would quietly answer
        # the wrong route — which is how this test file's own first run failed.
        for fragment, answer in sorted(responses.items(), key=lambda kv: -len(kv[0])):
            if fragment in path:
                if isinstance(answer, BaseException):
                    raise answer
                return answer(params) if callable(answer) else answer
        raise AssertionError(f"unexpected path {path}")

    backend = HttpBackend.__new__(HttpBackend)
    backend._get = _get  # type: ignore[method-assign]
    return backend


def _availability(*starts: str) -> dict[str, Any]:
    return {
        "slots": [
            {"start_at": f"2026-09-19T{s}:00+10:00", "end_at": f"2026-09-19T{s}:00+10:00"}
            for s in starts
        ]
    }


def _ask(backend: HttpBackend, service: str = "Mens Cut", staff: str | None = None) -> Any:
    day = datetime(2026, 9, 19, 12, 0, tzinfo=UTC)
    return asyncio.run(
        backend.get_availability(Principal(user_id="u1"), BUSINESS, service, staff, day, day)
    )


class TestASlotIsReadNeverInvented:
    def test_slots_carry_the_staff_and_location_they_belong_to(self) -> None:
        """The route answers only start/end. Who and where are stamped from what was READ — the
        service-staff roster and the profile's own location — never inferred from anything else.
        """
        backend = _backend_returning(
            {
                "profile": _profile(),
                "/services/": [{"id": "st_1", "display_name": "Ruby Nguyen"}],
                "availability": _availability("14:45"),
            }
        )
        slots = _ask(backend)

        assert len(slots) == 1
        assert slots[0].staff_name == "Ruby Nguyen"
        assert slots[0].staff_id == "st_1"
        assert slots[0].location_id == LOCATION
        assert slots[0].timezone == "Australia/Brisbane"

    def test_every_eligible_staff_member_is_asked_and_their_slots_merged(self) -> None:
        """ "When can I get a cut on Friday" is a question about the shop, not one person."""
        backend = _backend_returning(
            {
                "profile": _profile(),
                "/services/": [
                    {"id": "st_1", "display_name": "Ruby Nguyen"},
                    {"id": "st_2", "display_name": "Grace Okafor"},
                ],
                "availability": _availability("14:45"),
            }
        )
        slots = _ask(backend)
        assert {s.staff_name for s in slots} == {"Ruby Nguyen", "Grace Okafor"}

    def test_slots_come_back_earliest_first(self) -> None:
        """A model reading only the head of the list must offer the soonest time."""
        answers = iter([_availability("16:00"), _availability("09:15")])
        backend = _backend_returning(
            {
                "profile": _profile(),
                "/services/": [
                    {"id": "st_1", "display_name": "Amy Ainsworth"},
                    {"id": "st_2", "display_name": "Zoe Zammit"},
                ],
                "availability": lambda _params: next(answers),
            }
        )
        slots = _ask(backend)
        assert [s.start_at.strftime("%H:%M") for s in slots] == ["09:15", "16:00"]
        # The names are chosen so TIME is the only key that produces this order. Amy is asked
        # first and answers 16:00; Zoe is asked second and answers 09:15. So the earliest slot is
        # both the LAST one fetched and the alphabetically-LAST staff member's — sorting by fetch
        # order or by name would each leave 16:00 at the head, and only sorting by start time puts
        # 09:15 there. Without this pair the assertion above passes under all three keys.
        assert slots[0].staff_name == "Zoe Zammit"
        assert slots[-1].staff_name == "Amy Ainsworth"

    def test_the_date_range_is_asked_in_the_locations_own_zone(self) -> None:
        """An instant at 23:30 in Brisbane is ALREADY TOMORROW in UTC. Formatting the range in
        UTC would ask for the wrong day — the exact class of error the date path exists to stop.
        """
        seen: dict[str, Any] = {}

        def _capture(params: dict[str, Any]) -> dict[str, Any]:
            seen.update(params)
            return {"slots": []}

        backend = _backend_returning(
            {
                "profile": _profile(),
                "/services/": [{"id": "st_1", "display_name": "Ruby Nguyen"}],
                "availability": _capture,
            }
        )
        # 23:30 UTC on the 18th is ALREADY 09:30 on the 19th in Brisbane (UTC+10). The two dates
        # genuinely differ at this instant, so formatting the range in UTC asks for the 18th — the
        # wrong day — and this assertion can only pass if the location's own zone was used.
        late = datetime(2026, 9, 18, 23, 30, tzinfo=UTC)
        asyncio.run(
            backend.get_availability(
                Principal(user_id="u1"), BUSINESS, "Mens Cut", None, late, late
            )
        )
        assert seen["from"] == "2026-09-19"
        assert seen["to"] == "2026-09-19"

    def test_one_unreadable_staff_member_does_not_lose_everyone_elses_slots(self) -> None:
        """Same posture as search enrichment: one bad row must not be reported as an empty shop."""
        answers = iter([BackendError("unreachable"), _availability("10:00")])

        def _next(_params: dict[str, Any]) -> Any:
            answer = next(answers)
            if isinstance(answer, BaseException):
                raise answer
            return answer

        backend = _backend_returning(
            {
                "profile": _profile(),
                "/services/": [
                    {"id": "st_1", "display_name": "Ruby Nguyen"},
                    {"id": "st_2", "display_name": "Grace Okafor"},
                ],
                "availability": _next,
            }
        )
        slots = _ask(backend)
        assert [s.staff_name for s in slots] == ["Grace Okafor"]


class TestAWrongQuestionIsRefusedNotAnswered:
    def test_a_service_the_shop_does_not_sell_refuses_and_names_the_menu(self) -> None:
        """Not fuzzy, on purpose: quoting one service's slots at another's price is how the
        concierge fabricated an appointment. The refusal is actionable, not a dead end."""
        with pytest.raises(BackendError) as exc:
            _resolve_service_id(_profile(), "Hot Stone Massage")
        message = str(exc.value)
        assert "does not offer" in message
        assert "Mens Cut" in message and "Beard Trim" in message
        assert "do not substitute one yourself" in message
        # Golden BK-15 (round 5, FX-20): the venue's other services are one way on; a place
        # that does what they asked for is the other.
        assert "or a place that does Hot Stone Massage" in message

    def test_matching_is_case_and_space_insensitive_but_never_approximate(self) -> None:
        assert _resolve_service_id(_profile(), "  mens cut  ") == SERVICE_ID
        with pytest.raises(BackendError):
            _resolve_service_id(_profile(), "cut")

    def test_no_identifier_leaks_into_a_refusal(self) -> None:
        """INV-003: speakable names cross the vendor boundary, ids never do."""
        with pytest.raises(BackendError) as exc:
            _resolve_service_id(_profile(), "Hot Stone Massage")
        assert SERVICE_ID not in str(exc.value)
        assert BUSINESS not in str(exc.value)

    def test_an_empty_service_menu_says_so_rather_than_offering_nothing(self) -> None:
        """The seed defect's own signature: published, readable, and offering nothing bookable."""
        with pytest.raises(BackendError) as exc:
            _resolve_service_id({"services": []}, "Mens Cut")
        assert "no bookable services" in str(exc.value)

    def test_a_named_staff_member_nobody_matches_refuses_rather_than_widening(self) -> None:
        """Quietly falling back to the whole shop answers a question the caller did not ask."""
        roster = [{"id": "st_1", "display_name": "Ruby Nguyen"}]
        with pytest.raises(BackendError) as exc:
            _parse_service_staff(roster, "Nobody McGhost")
        assert "Ruby Nguyen" in str(exc.value)
        assert "st_1" not in str(exc.value)


class TestAnEmptyAnswerIsATrueAnswer:
    def test_nobody_free_returns_empty_rather_than_raising(self) -> None:
        """Verified against a running backend: a staff member not rostered that day answers
        exactly this. Empty must stay distinguishable from a failure (EC-008)."""
        assert (
            _parse_slots(
                {"slots": []},
                location_id=LOCATION,
                timezone="Australia/Brisbane",
                staff_id="st_1",
                staff_name="Ruby",
            )
            == []
        )

    def test_a_service_with_nobody_assigned_is_empty_not_an_error(self) -> None:
        assert _parse_service_staff([], None) == []

    def test_a_body_that_is_not_a_slot_list_is_a_failure(self) -> None:
        """An empty result and an unreadable one must never collapse into the same answer."""
        for bad in ({}, {"slots": "soon"}, None):
            with pytest.raises(BackendError):
                _parse_slots(
                    bad,
                    location_id=LOCATION,
                    timezone="Australia/Brisbane",
                    staff_id="st_1",
                    staff_name="Ruby",
                )

    def test_a_slot_with_no_timezone_raises_rather_than_being_assumed(self) -> None:
        """INV-003: the zone a booking is made against is never guessed."""
        with pytest.raises(BackendError):
            _parse_slots(
                {"slots": [{"start_at": "2026-09-19T14:45:00", "end_at": "2026-09-19T15:15:00"}]},
                location_id=LOCATION,
                timezone="Australia/Brisbane",
                staff_id="st_1",
                staff_name="Ruby",
            )


class TestTheZoneIsAskedForByBusiness:
    """#1133: the profile route is keyed by BUSINESS and returns its location inline."""

    def test_the_owning_business_is_what_goes_in_the_path(self) -> None:
        calls: list[str] = []
        backend = _backend_returning({"profile": _profile()}, calls)

        zone = asyncio.run(backend.location_timezone(LOCATION, BUSINESS))

        assert zone == "Australia/Brisbane"
        assert calls == [f"/v1/marketplace/businesses/{BUSINESS}/profile"]
        # The defect in one assertion: the location id must not be what is asked for.
        assert LOCATION not in calls[0]

    def test_a_profile_naming_a_different_location_still_refuses(self) -> None:
        """Fails closed rather than returning some other branch's clock."""
        backend = _backend_returning({"profile": _profile()})
        with pytest.raises(BackendError):
            asyncio.run(backend.location_timezone("loc_elsewhere", BUSINESS))

    def test_without_a_business_id_it_degrades_exactly_as_before(self) -> None:
        """Kept so a caller holding only a location id fails the old way, not a new way."""
        calls: list[str] = []
        backend = _backend_returning({"profile": _profile()}, calls)
        asyncio.run(backend.location_timezone(LOCATION))
        assert calls == [f"/v1/marketplace/businesses/{LOCATION}/profile"]


class TestAStylistWithNoNameIsStillAsked:
    """Recorded on dev, 6 Oct 2026: Glow Salon (New York) had free slots 8am-8pm, and the concierge
    said it had no availability. Its only stylist came back ``{"display_name": ""}``, the roster
    parser skipped every nameless row, nobody was left to ask, and no availability read was ever
    made — so an open salon read as fully booked. A missing name is a data problem to log, never a
    reason to stop asking."""

    @pytest.mark.parametrize("row", [{"display_name": ""}, {"display_name": None}, {}])
    def test_a_nameless_stylist_is_asked_and_said_back_as_a_stylist(
        self, row: dict[str, Any]
    ) -> None:
        calls: list[str] = []
        backend = _backend_returning(
            {
                "profile": _profile(),
                "/services/": [{"id": "st_1", **row}],
                "availability": _availability("10:00", "11:00"),
            },
            calls,
        )
        slots = _ask(backend)

        assert any("availability" in path for path in calls), "nobody was asked"
        assert [s.staff_name for s in slots] == ["a stylist", "a stylist"]
        assert {s.staff_id for s in slots} == {"st_1"}

    def test_named_and_nameless_stylists_are_both_asked(self) -> None:
        backend = _backend_returning(
            {
                "profile": _profile(),
                "/services/": [
                    {"id": "st_1", "display_name": "Ruby Nguyen"},
                    {"id": "st_2", "display_name": "  "},
                ],
                "availability": _availability("14:45"),
            }
        )
        assert {s.staff_name for s in _ask(backend)} == {"Ruby Nguyen", "a stylist"}

    def test_a_named_request_still_narrows_to_that_person_only(self) -> None:
        roster = [{"id": "st_1", "display_name": "Ruby Nguyen"}, {"id": "st_2", "display_name": ""}]
        assert _parse_service_staff(roster, "ruby nguyen") == [("st_1", "Ruby Nguyen")]

    def test_the_stand_in_is_never_a_name_anyone_can_ask_for(self) -> None:
        """The model sees "a stylist" on masked slots and may echo it back as ``staff_name``."""
        roster = [{"id": "st_1", "display_name": "Ruby Nguyen"}, {"id": "st_2", "display_name": ""}]
        with pytest.raises(BackendError) as exc:
            _parse_service_staff(roster, "a stylist")
        assert "nobody called 'a stylist'" in str(exc.value)

    def test_a_refusal_over_a_nameless_roster_still_says_who_can_do_it(self) -> None:
        roster = [{"id": "st_1", "display_name": ""}, {"id": "st_2"}]
        with pytest.raises(BackendError) as exc:
            _parse_service_staff(roster, "Sarah")
        message = str(exc.value)
        assert "It can be done by: a stylist." in message, "once, not once per nameless row"
        assert "st_1" not in message and "st_2" not in message

    def test_the_data_problem_is_logged_without_an_identifier(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="concierge.tools.backend_http"):
            _parse_service_staff([{"id": "st_secret", "display_name": ""}], None)
        [record] = [r for r in caplog.records if "no name" in r.getMessage()]
        assert "st_secret" not in record.getMessage()

    def test_a_roster_nobody_in_which_can_be_identified_is_a_failure_not_empty(self) -> None:
        """Rows with no id cannot be asked about; ``[]`` would read as "nobody free"."""
        with pytest.raises(BackendError):
            _parse_service_staff([{"display_name": "Ruby"}, "junk"], None)
