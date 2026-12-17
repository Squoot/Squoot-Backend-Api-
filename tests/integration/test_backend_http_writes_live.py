"""LIVE tier for the WRITE path: the real HTTP backend client driven through a booking's whole life.

``test_backend_http_live.py`` proves the reads against a running backend. This module does the
same for the writes (``concierge-real-booking-writes``, SC-001, SC-005): propose, commit, replay,
reschedule and cancel against Go's two-phase booking holds, each change observed in the backend's
OWN bookings list rather than in what a commit said.

**This suite WRITES, so it is opt-in twice over.** It runs only when

* ``CONCIERGE_TEST_WRITES=1`` (a deliberate yes, never inferred from the other settings), and
* the base URL's parsed host is on the allowlist (``api.dev.squoot.com``, ``localhost``,
  ``127.0.0.1``: the same one ``--backend real`` uses, imported not copied), and
* caller A's token and user id, and the business and service to book, are all set.

Settings, all environment variables::

    CONCIERGE_TEST_WRITES=1
    CONCIERGE_TEST_BACKEND_BASE_URL   (default http://localhost:8080)
    CONCIERGE_TEST_CALLER_A_TOKEN / CONCIERGE_TEST_CALLER_A_USER_ID
    CONCIERGE_TEST_EVAL_BUSINESS / CONCIERGE_TEST_EVAL_SERVICE   (business id, service name)

    CONCIERGE_TEST_WRITES=1 uv run pytest tests/integration/test_backend_http_writes_live.py -q -s

Anything else skips each live test with the precise reason. A skip is the hazard this feature
exists to avoid, so ``test_write_live_suite_reports_it_ran`` (TC-099) is NEVER skipped: it passes
either way and says plainly, as a recorded property and a printed line, whether the suite ran
against a running backend or why it did not.

Everything the scenario creates is undone in a ``finally`` (a cancel, proposed and committed the
way the product does it; any open hold released). A cleanup that fails is reported, never masked.
"""

from __future__ import annotations

import os
import sys
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from concierge.evals.environment import (
    ENV_BASE_URL,
    ENV_BUSINESS,
    ENV_SERVICE,
    ENV_TOKEN,
    ENV_USER_ID,
    PERMITTED_HOSTS,
    EvalEnvironmentError,
    check_permitted_host,
)
from concierge.tools.contracts import Booking, BookingStatus, HoldAction
from concierge.tools.principal import Principal

ENV_WRITES = "CONCIERGE_TEST_WRITES"

#: The backend refuses a cancel inside 24h; two days out keeps teardown always permitted.
MIN_DAYS_OUT = 2

_ACTIVE = frozenset({BookingStatus.PENDING, BookingStatus.CONFIRMED})

WRITE_LIVE_LEDGER: dict[str, bool] = {}
"""Whether each live write test ran (SC-005); the never-skipped reporter reads it back."""


def _setting(name: str) -> str:
    return os.environ.get(name, "")


def _base_url() -> str:
    return _setting(ENV_BASE_URL) or "http://localhost:8080"


def write_skip_reason() -> str | None:
    """Why the live write suite cannot run right now, or None when it can. Read at call time."""
    if _setting(ENV_WRITES) != "1":
        return f"{ENV_WRITES}=1 is not set: this suite books and cancels real appointments"
    try:
        check_permitted_host(_base_url())
    except EvalEnvironmentError as exc:
        return f"host not on the allowlist {sorted(PERMITTED_HOSTS)}: {exc}"
    missing = [n for n in (ENV_TOKEN, ENV_USER_ID, ENV_BUSINESS, ENV_SERVICE) if not _setting(n)]
    if missing:
        return f"missing settings: {', '.join(missing)}"
    return None


def _skip_unless_enabled() -> None:
    reason = write_skip_reason()
    if reason is not None:
        pytest.skip(f"live write suite did not run: {reason}")


def _caller() -> Principal:
    return Principal(user_id=_setting(ENV_USER_ID), access_token=_setting(ENV_TOKEN))


def _backend() -> Any:
    from concierge.tools.backend_http import HttpBackend

    return HttpBackend(base_url=_base_url())


def _key(label: str) -> str:
    return f"sq-live-{label}-{uuid.uuid4().hex[:16]}"


async def _commit_cancel(http: Any, principal: Principal, appointment_id: str) -> None:
    hold = await http.create_hold(principal, HoldAction.CANCEL, appointment_id=appointment_id)
    try:
        await http.confirm_hold(principal, hold.hold_id, _key("cleanup"))
    except Exception:
        try:
            await http.release_hold(principal, hold.hold_id)
        except Exception:  # the hold simply lapses; the commit failure is what gets reported
            pass
        raise


async def _cleanup(
    http: Any,
    principal: Principal,
    before: set[str] | None,
    created: dict[str, str],
    open_holds: list[str],
) -> list[str]:
    """Undo everything this scenario made. Returns the failures; never raises."""
    failures: list[str] = []
    for hold_id in open_holds:
        try:
            await http.release_hold(principal, hold_id)
        except Exception as exc:
            failures.append(f"release hold: {exc}")
    try:
        listed = {b.booking_ref: b for b in await http.my_bookings(principal)}
    except Exception as exc:
        return [*failures, f"could not list bookings to clean up: {exc}"]
    for ref, booking in listed.items():
        ours = ref in created or (before is not None and ref not in before)
        if not ours or booking.status not in _ACTIVE:
            continue
        appointment_id = booking.appointment_id or created.get(ref)
        if not appointment_id:
            failures.append(f"{ref}: still active and no appointment id to cancel it by")
            continue
        try:
            await _commit_cancel(http, principal, appointment_id)
        except Exception as exc:
            failures.append(f"{ref}: {exc}")
    return failures


async def _two_slots(http: Any, principal: Principal) -> tuple[Any, Any]:
    """Two different free slots, both at least MIN_DAYS_OUT days from now."""
    earliest = datetime.now(UTC) + timedelta(days=MIN_DAYS_OUT, hours=1)
    slots = await http.get_availability(
        principal,
        _setting(ENV_BUSINESS),
        _setting(ENV_SERVICE),
        None,
        earliest,
        earliest + timedelta(days=7),
    )
    usable = sorted((s for s in slots if s.start_at >= earliest), key=lambda s: s.start_at)
    if len(usable) < 2:
        pytest.fail(
            f"need two free {_setting(ENV_SERVICE)!r} slots at least {MIN_DAYS_OUT} days out at "
            f"the test business; the backend listed {len(usable)}"
        )
    first = usable[0]
    second = next((s for s in usable[1:] if s.start_at != first.start_at), None)
    if second is None:
        pytest.fail("the free slots all start at the same instant; cannot pick a reschedule target")
    return first, second


def _find(listed: list[Booking], ref: str) -> Booking | None:
    return next((b for b in listed if b.booking_ref == ref), None)


async def test_tc096_a_booking_is_made_replayed_moved_and_cancelled_for_real() -> None:
    """TC-096 (SC-001, live): check, propose, commit, replay, reschedule, cancel, in order, each
    change visible in the backend's own bookings list; cleanup runs in ``finally``."""
    _skip_unless_enabled()
    WRITE_LIVE_LEDGER["tc096"] = True

    http = _backend()
    principal = _caller()
    business_id = _setting(ENV_BUSINESS)
    service = _setting(ENV_SERVICE)

    before: set[str] | None = None
    created: dict[str, str] = {}
    open_holds: list[str] = []
    try:
        before = {b.booking_ref for b in await http.my_bookings(principal)}
        slot_a, slot_b = await _two_slots(http, principal)

        # The structural clash check answers for the slot before anything is proposed.
        check = await http.check_schedule(
            principal,
            business_id=business_id,
            location_id=slot_a.location_id,
            service=service,
            start_at=slot_a.start_at,
        )
        assert check.slot is not None

        # Propose and commit the create.
        hold = await http.create_hold(
            principal,
            HoldAction.CREATE,
            business_id=business_id,
            service=service,
            start_at=slot_a.start_at,
            location_id=slot_a.location_id,
        )
        open_holds.append(hold.hold_id)
        assert hold.action == HoldAction.CREATE
        key = _key("create")
        booking = await http.confirm_hold(principal, hold.hold_id, key)
        open_holds.remove(hold.hold_id)
        assert isinstance(booking, Booking)
        created[booking.booking_ref] = booking.appointment_id or ""
        assert booking.status in _ACTIVE

        # The same key again is a replay: the same booking, never a second one.
        replay = await http.confirm_hold(principal, hold.hold_id, key)
        assert isinstance(replay, Booking)
        assert replay.booking_ref == booking.booking_ref, "a replayed commit made another booking"

        listed = await http.my_bookings(principal)
        mine = _find(listed, booking.booking_ref)
        assert mine is not None and mine.status in _ACTIVE, (
            "the new booking is not in the backend's own list"
        )
        assert sum(1 for b in listed if b.booking_ref not in before) == 1, (
            "the replay left more than one new booking"
        )
        appointment_id = mine.appointment_id or booking.appointment_id
        assert appointment_id, "the backend's own list gave no id to move the booking by"
        created[booking.booking_ref] = appointment_id

        # Reschedule: propose, commit; the replacement is listed and the original is not active.
        move = await http.create_hold(
            principal,
            HoldAction.RESCHEDULE,
            appointment_id=appointment_id,
            business_id=business_id,
            location_id=slot_b.location_id,
            start_at=slot_b.start_at,
        )
        open_holds.append(move.hold_id)
        moved = await http.confirm_hold(principal, move.hold_id, _key("reschedule"))
        open_holds.remove(move.hold_id)
        assert isinstance(moved, Booking)
        created[moved.booking_ref] = moved.appointment_id or ""

        listed = await http.my_bookings(principal)
        replacement = _find(listed, moved.booking_ref)
        assert replacement is not None and replacement.status in _ACTIVE, (
            "the replacement booking is not in the backend's own list"
        )
        original = _find(listed, booking.booking_ref)
        if moved.booking_ref != booking.booking_ref:
            assert original is None or original.status not in _ACTIVE, (
                "the original booking is still active after it was rescheduled"
            )
        created[moved.booking_ref] = replacement.appointment_id or moved.appointment_id or ""

        # Cancel the replacement: propose, commit; it is cancelled or gone.
        cancel = await http.create_hold(
            principal, HoldAction.CANCEL, appointment_id=created[moved.booking_ref]
        )
        open_holds.append(cancel.hold_id)
        await http.confirm_hold(principal, cancel.hold_id, _key("cancel"))
        open_holds.remove(cancel.hold_id)

        listed = await http.my_bookings(principal)
        gone = _find(listed, moved.booking_ref)
        assert gone is None or gone.status == BookingStatus.CANCELLED, (
            "the cancelled booking is still active in the backend's own list"
        )
    finally:
        failures = await _cleanup(http, principal, before, created, open_holds)
        if failures:
            report = "live write cleanup FAILED, clean up by hand: " + "; ".join(failures)
            if sys.exc_info()[0] is None:
                pytest.fail(report)
            print(report, file=sys.stderr)  # an assertion is already failing: report, don't mask


def test_write_live_suite_reports_it_ran(record_property: Any) -> None:
    """TC-099 (SC-005): the live write suite says whether it ran against a running backend.

    NEVER skipped. It passes either way; what it must do is state plainly which happened, so a
    green summary line cannot stand in for a suite that never touched a backend."""
    reason = write_skip_reason()
    if reason is not None:
        statement = f"live write suite did NOT run against a backend: {reason}"
        assert statement
        # Not skipping is the point: an enabled suite whose tests never recorded a run is the
        # failure this guards, and it cannot be read off a skipped test.
    else:
        statement = f"live write suite ran against {_base_url()}"
        assert WRITE_LIVE_LEDGER.get("tc096") is True, (
            "the live write suite is enabled but TC-096 did not record a run - it skipped silently"
        )
    record_property("write_live_suite", statement)
    print(f"\n[write-live] {statement}")
