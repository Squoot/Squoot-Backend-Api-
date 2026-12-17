"""An availability question the backend REFUSED is never answered as "nobody is free".

``get_availability`` asks the route once per eligible staff member and merges the answers. When
every one of those reads failed the merge was an empty list, and an empty list is what a model
reads as "fully booked" — a false fact about the business, spoken as truth. The route's two real
refusals are specific and worth saying in words: a 422 (a date beyond how far ahead the business
takes bookings, or an inverted range) and a 429 (the per-IP rate limit).

Also pinned here: a NAIVE datetime — what the model's "2026-09-19T23:30:00" parses to — is the
location's wall-clock, not whatever zone the server process happens to run in.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest

from concierge.tools.backend import BackendError
from concierge.tools.backend_http import BackendStatusError
from concierge.tools.principal import Principal

from .test_availability_comes_from_the_real_backend import (
    BUSINESS,
    _availability,
    _backend_returning,
    _profile,
)

TWO_STAFF = [{"id": "st_1", "display_name": "Ruby"}, {"id": "st_2", "display_name": "Sam"}]


def _ask(backend: Any, date_from: datetime, date_to: datetime) -> Any:
    return asyncio.run(
        backend.get_availability(
            Principal(user_id="u1"), BUSINESS, "Mens Cut", None, date_from, date_to
        )
    )


DAY = datetime(2026, 9, 19, 12, 0, tzinfo=UTC)


def _failing(error: BaseException) -> Any:
    return _backend_returning(
        {"profile": _profile(), "/services/": TWO_STAFF, "availability": error}
    )


class TestEveryReadFailing:
    def test_a_422_says_the_date_is_beyond_how_far_ahead_bookings_are_taken(self) -> None:
        with pytest.raises(BackendError) as exc:
            _ask(_failing(BackendStatusError(422, "date out of range")), DAY, DAY)
        message = str(exc.value)
        assert "how far ahead" in message
        assert "fully booked" in message, "it must say what NOT to conclude"

    def test_a_429_says_the_booking_system_is_busy(self) -> None:
        with pytest.raises(BackendError) as exc:
            _ask(_failing(BackendStatusError(429, "")), DAY, DAY)
        assert "busy" in str(exc.value)

    def test_any_other_failure_says_it_could_not_be_read(self) -> None:
        with pytest.raises(BackendError) as exc:
            _ask(_failing(BackendError("timed out")), DAY, DAY)
        assert "could not read" in str(exc.value)

    def test_a_422_wins_over_a_429_because_it_is_the_one_the_caller_can_act_on(self) -> None:
        answers = iter([BackendStatusError(429, ""), BackendStatusError(422, "")])

        def _next(_params: dict[str, Any]) -> Any:
            raise next(answers)

        backend = _backend_returning(
            {"profile": _profile(), "/services/": TWO_STAFF, "availability": _next}
        )
        with pytest.raises(BackendError, match="how far ahead"):
            _ask(backend, DAY, DAY)

    def test_the_refusal_carries_no_identifier(self) -> None:
        with pytest.raises(BackendError) as exc:
            _ask(_failing(BackendStatusError(422, "")), DAY, DAY)
        assert BUSINESS not in str(exc.value) and "st_1" not in str(exc.value)


class TestPartialAndEmptyAreStillAnswers:
    def test_one_failed_read_still_returns_the_slots_that_arrived(self) -> None:
        answers = iter([BackendStatusError(429, ""), _availability("14:45")])

        def _next(_params: dict[str, Any]) -> Any:
            answer = next(answers)
            if isinstance(answer, BaseException):
                raise answer
            return answer

        backend = _backend_returning(
            {"profile": _profile(), "/services/": TWO_STAFF, "availability": _next}
        )
        assert len(_ask(backend, DAY, DAY)) == 1

    def test_nobody_free_is_still_an_empty_list(self) -> None:
        backend = _backend_returning(
            {"profile": _profile(), "/services/": TWO_STAFF, "availability": {"slots": []}}
        )
        assert _ask(backend, DAY, DAY) == []

    def test_nobody_assigned_to_the_service_is_still_an_empty_list_not_a_failure(self) -> None:
        backend = _backend_returning(
            {"profile": _profile(), "/services/": [], "availability": _availability()}
        )
        assert _ask(backend, DAY, DAY) == []


class TestANaiveDatetimeIsTheLocationsWallClock:
    def test_it_is_attached_to_the_locations_zone_not_read_in_the_servers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import time

        # A process running far from Brisbane: 23:30 "naive" read in America/Los_Angeles and
        # converted would land on the 20th in Brisbane; as Brisbane wall-clock it is the 19th.
        monkeypatch.setenv("TZ", "America/Los_Angeles")
        time.tzset()
        try:
            seen: dict[str, Any] = {}

            def _capture(params: dict[str, Any]) -> dict[str, Any]:
                seen.update(params)
                return {"slots": []}

            backend = _backend_returning(
                {"profile": _profile(), "/services/": TWO_STAFF[:1], "availability": _capture}
            )
            late = datetime(2026, 9, 19, 23, 30)  # naive
            _ask(backend, late, late)
        finally:
            monkeypatch.undo()
            time.tzset()

        assert seen["from"] == "2026-09-19"
        assert seen["to"] == "2026-09-19"

    def test_a_naive_time_that_does_not_exist_in_the_zone_is_refused_like_the_stub_does(
        self,
    ) -> None:
        from concierge.tools.backend import _as_local

        with pytest.raises(BackendError, match="does not exist"):
            _as_local(datetime(2026, 3, 8, 2, 30), "America/New_York")


class TestTheModelHearsWhyThroughTheRealTool:
    """The two refusals above, read off the `get_availability` TOOL the model actually calls — a
    refusal the wrapper swallowed, or re-raised past the model, would never be heard."""

    @staticmethod
    def _tool_answer(backend: Any, service: str) -> Any:
        from concierge.tools import build_tools
        from concierge.tools.handles import InMemoryHandleStore
        from concierge.tools.principal import PRINCIPAL_CONFIG_KEY

        tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}
        config = {
            "configurable": {
                PRINCIPAL_CONFIG_KEY: Principal(user_id="u1", access_token="t"),
                "thread_id": "availability-thread",
            }
        }
        args = {
            "business_id": BUSINESS,
            "service": service,
            "date_from": DAY.isoformat(),
            "date_to": DAY.isoformat(),
        }
        return asyncio.run(tools["get_availability"].ainvoke(args, config=config))

    def test_a_service_name_that_misses_comes_back_with_the_menu(self) -> None:
        backend = _backend_returning(
            {"profile": _profile(), "/services/": TWO_STAFF, "availability": _availability()}
        )
        answer = self._tool_answer(backend, "Skin Fade")
        assert isinstance(answer, str)
        assert "Mens Cut" in answer and "Beard Trim" in answer
        assert "svc_1" not in answer

    def test_every_staff_read_failing_comes_back_as_why(self) -> None:
        answer = self._tool_answer(_failing(BackendStatusError(422, "")), "Mens Cut")
        assert isinstance(answer, str)
        assert "how far ahead" in answer and "fully booked" in answer
