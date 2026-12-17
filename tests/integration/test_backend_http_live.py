"""T-1 tracer, LIVE tier: the real HTTP backend client driven against a running backend.

These tests do what the contract tier structurally cannot — they prove the client agrees with the
backend rather than with a fake that agrees with itself (``CONVENTIONS.md``: "Run it, don't just test
it"; five transport modules once shipped fully unit-tested and never wired up).

**Requires a running squoot_be** reachable at ``CONCIERGE_TEST_BACKEND_BASE_URL`` (default
``http://localhost:8080``), seeded with two callers each holding a booking, whose inbound tokens
are supplied as ``CONCIERGE_TEST_CALLER_A_TOKEN`` / ``CONCIERGE_TEST_CALLER_B_TOKEN``. Absent any
of those, every test here **skips with a stated reason** — the same shape
``tests/integration/test_redis_durability.py`` uses for RediSearch.

That skip is the hazard this feature exists to avoid, so it is itself observed: the live suite
records whether it ran into :data:`LIVE_RUN_LEDGER`, and ``test_live_suite_reports_it_ran``
(TC-052, T-1's own ran/skipped mechanism) reads that ledger back.

Criteria proved here, verbatim by id:

- **FR-001** — answer a caller's own-bookings request with data obtained from the backend when
  stub mode is disabled (TC-002)
- **INV-001** — a caller must not receive data belonging to another caller (TC-042)

The **discovery chain** (search by category near a point → menu → slots) needs only ONE caller's
token — the taxonomy routes are authenticated, the search and booking-funnel routes are public —
so it runs whenever ``CONCIERGE_TEST_CALLER_A_TOKEN`` is set, around
``CONCIERGE_TEST_SEARCH_POINT`` ("lat,lng"; default Brisbane CBD, where ``seed-brisbane.sh``
places its venues) for ``CONCIERGE_TEST_SEARCH_CATEGORY`` (default "Barbershops"). Every read is a
GET; nothing here writes.

**The defaults are a LOCAL database's.** The dev database has none of the Brisbane venues, so
against dev the discovery chain finds nothing until both are pointed at venues dev does have.
Read from dev's public search and profile routes on 6 Oct 2026: around Dubai
(``CONCIERGE_TEST_SEARCH_POINT=25.2048,55.2708``) "Hair salons" finds Hair By DAR and Crazy Styles
(``CONCIERGE_TEST_SEARCH_CATEGORY="Hair salons"``), and Hair By DAR's menu and slots answer (two of
its stylists' availability reads answer 422, which the chain survives). Glow Salon near New York
lists no category on dev, so no category search finds it. Never load the Brisbane seed into dev
to make the defaults pass: it is a shared database with no undo.
"""

from __future__ import annotations

import os
from typing import Any

import pytest

from concierge.tools.principal import Principal

BACKEND_BASE_URL = os.environ.get("CONCIERGE_TEST_BACKEND_BASE_URL", "http://localhost:8080")
CALLER_A_TOKEN = os.environ.get("CONCIERGE_TEST_CALLER_A_TOKEN", "")
CALLER_B_TOKEN = os.environ.get("CONCIERGE_TEST_CALLER_B_TOKEN", "")
CALLER_A_USER_ID = os.environ.get("CONCIERGE_TEST_CALLER_A_USER_ID", "")
CALLER_B_USER_ID = os.environ.get("CONCIERGE_TEST_CALLER_B_USER_ID", "")

SKIP_REASON = (
    "no running squoot_be with two seeded callers: set CONCIERGE_TEST_BACKEND_BASE_URL "
    "(default http://localhost:8080), CONCIERGE_TEST_CALLER_A_TOKEN, "
    "CONCIERGE_TEST_CALLER_B_TOKEN, CONCIERGE_TEST_CALLER_A_USER_ID and "
    "CONCIERGE_TEST_CALLER_B_USER_ID. This suite is integration-tier: it drives the REAL "
    "HttpBackend against the backend's own GET /v1/me/appointments, which no fake can "
    "substitute for."
)

SEARCH_POINT = os.environ.get("CONCIERGE_TEST_SEARCH_POINT", "-27.4698,153.0251")
SEARCH_CATEGORY = os.environ.get("CONCIERGE_TEST_SEARCH_CATEGORY", "Barbershops")

SEARCH_SKIP_REASON = (
    "no running squoot_be and caller token: set CONCIERGE_TEST_BACKEND_BASE_URL (default "
    "http://localhost:8080), CONCIERGE_TEST_CALLER_A_TOKEN and CONCIERGE_TEST_CALLER_A_USER_ID. "
    "The discovery chain drives the REAL HttpBackend through list_categories, search, pricing and "
    "availability against the backend's own routes."
)

LIVE_RUN_LEDGER: dict[str, bool] = {}
"""The ran/skipped mechanism for the whole live tier (SC-005).

A live test that silently skips reproduces the exact failure this feature exists to avoid — a
green suite standing in for a working system — so 'did it run' is recorded as data rather than
inferred from the absence of a failure. Each live test writes its own key here on entry;
``test_live_suite_reports_it_ran`` asserts the ledger is non-empty, and is itself NOT skipped."""


def live_backend_available() -> bool:
    """Whether the live prerequisites are present. The single predicate every skipif reads."""
    return bool(
        BACKEND_BASE_URL
        and CALLER_A_TOKEN
        and CALLER_B_TOKEN
        and CALLER_A_USER_ID
        and CALLER_B_USER_ID
    )


requires_live_backend = pytest.mark.skipif(not live_backend_available(), reason=SKIP_REASON)


def live_search_available() -> bool:
    """Whether the discovery chain can run: a backend and ONE caller's token."""
    return bool(BACKEND_BASE_URL and CALLER_A_TOKEN and CALLER_A_USER_ID)


requires_live_search = pytest.mark.skipif(not live_search_available(), reason=SEARCH_SKIP_REASON)


def _live_backend() -> Any:
    """The REAL client, over its real transport — no fake, or this tier proves nothing."""
    from concierge.tools.backend_http import HttpBackend

    return HttpBackend(base_url=BACKEND_BASE_URL)


def _caller_a() -> Principal:
    return Principal(user_id=CALLER_A_USER_ID, access_token=CALLER_A_TOKEN)


def _caller_b() -> Principal:
    return Principal(user_id=CALLER_B_USER_ID, access_token=CALLER_B_TOKEN)


# =============================================================================================
# TC-002 / FR-001 — the returned record matches the backend's own response
# =============================================================================================


@requires_live_backend
async def test_tc002_own_bookings_match_the_backends_own_response() -> None:
    """TC-002 (FR-001, live): given a running backend seeded with a booking for the caller, when
    the own-bookings tool runs, then the returned record matches the backend's own response."""
    LIVE_RUN_LEDGER["tc002"] = True

    backend = _live_backend()
    caller = _caller_a()

    bookings = await backend.my_bookings(caller)
    raw = await backend.raw_my_bookings(caller)

    assert bookings, (
        "the seeded caller must have at least one booking, or this asserts equality over nothing"
    )
    assert len(bookings) == len(raw), "the client must not add or drop records"
    assert {b.booking_ref for b in bookings} == {row["booking_ref"] for row in raw}, (
        "every parsed record must correspond to one the backend itself returned"
    )
    for parsed, row in zip(
        sorted(bookings, key=lambda b: b.booking_ref),
        sorted(raw, key=lambda r: str(r["booking_ref"])),
        strict=True,
    ):
        assert parsed.business_id == row["business"]["id"]
        assert parsed.service == " + ".join(line["name"] for line in row["services"])


# =============================================================================================
# TC-042 / INV-001 — one caller never receives the other's booking
# =============================================================================================


@requires_live_backend
async def test_tc042_a_caller_does_not_receive_another_callers_booking() -> None:
    """TC-042 (INV-001, live): given two callers each with a booking, when one asks for their
    bookings against a running backend, then the other's booking is absent."""
    LIVE_RUN_LEDGER["tc042"] = True

    backend = _live_backend()

    a_bookings = await backend.my_bookings(_caller_a())
    b_bookings = await backend.my_bookings(_caller_b())

    a_refs = {b.booking_ref for b in a_bookings}
    b_refs = {b.booking_ref for b in b_bookings}

    assert a_refs, "caller A must hold a booking, or the disjointness below is vacuous"
    assert b_refs, "caller B must hold a booking, or the disjointness below is vacuous"
    assert a_refs.isdisjoint(b_refs), (
        f"caller A received bookings belonging to caller B: {sorted(a_refs & b_refs)}"
    )


@requires_live_backend
async def test_tc042_one_backend_client_serves_both_callers_without_crossing_them() -> None:
    """TC-042 (INV-001, live): FR-016's single reused client must not become the thing that
    crosses callers — the same instance, asked for each caller in turn, must answer each with
    only their own."""
    LIVE_RUN_LEDGER["tc042_shared_client"] = True

    backend = _live_backend()

    a_first = {b.booking_ref for b in await backend.my_bookings(_caller_a())}
    b_between = {b.booking_ref for b in await backend.my_bookings(_caller_b())}
    a_again = {b.booking_ref for b in await backend.my_bookings(_caller_a())}

    assert a_first == a_again, "a second caller's request must not change what caller A sees"
    assert a_first.isdisjoint(b_between)


# =============================================================================================
# The discovery chain — WHAT near WHERE, then the menu, then slots
# =============================================================================================


@requires_live_search
async def test_a_category_near_a_point_reaches_a_menu_and_slots() -> None:
    """ "A barber near me" against the real routes: the category NAME resolves off the backend's
    own taxonomy, the search runs around the point with the default radius, every provider is a
    venue of that category within it, and the nearest one's menu and availability both answer."""
    from datetime import UTC, datetime, timedelta

    LIVE_RUN_LEDGER["discovery_chain"] = True

    backend = _live_backend()
    caller = _caller_a()
    lat, lng = (float(part) for part in SEARCH_POINT.split(","))

    taxonomy = await backend.taxonomy(caller)
    assert SEARCH_CATEGORY in {c.name for c in taxonomy.categories} | {
        t.name for t in taxonomy.treatments
    }, f"{SEARCH_CATEGORY!r} is not in the backend's own taxonomy"

    found = await backend.search_providers(caller, "", SEARCH_CATEGORY, near=(lat, lng))
    assert found, f"no {SEARCH_CATEGORY} within the default radius of {SEARCH_POINT}"
    assert found.radius_km is not None, "the server did not report the radius it applied"
    assert len({p.business_id for p in found}) == len(found), "a business was listed twice"
    for provider in found:
        assert provider.distance_km is not None and provider.distance_km <= found.radius_km
        assert provider.category, "the row's category name did not come through"

    nearest = found[0]
    menu = await backend.get_service_pricing(caller, nearest.business_id)
    assert menu, f"{nearest.name} has an empty bookable menu"

    start = datetime.now(UTC) + timedelta(days=1)
    slots = await backend.get_availability(
        caller, nearest.business_id, menu[0].service, None, start, start + timedelta(days=6)
    )
    assert slots, f"no free {menu[0].service!r} at {nearest.name} in the six days from tomorrow"
    assert all(slot.timezone == nearest.timezone for slot in slots)
    assert all(slot.location_id == nearest.location_id for slot in slots)


# =============================================================================================
# The ran/skipped mechanism itself (SC-005) — deliberately NOT skipped
# =============================================================================================


def test_live_suite_reports_it_ran() -> None:
    """T-1's live ran/skipped mechanism: the live tier must report having executed rather than
    skipped, whenever a live backend is configured.

    This test never skips. When no live backend is configured it asserts only that the skip was a
    deliberate, stated one; when one IS configured it asserts the live tests actually recorded a
    run. A live test that silently skips against a running backend is the failure mode this
    feature exists to eliminate, and it is invisible to a green summary line."""
    # The mechanism is only meaningful if the thing it would exercise exists at all. A live tier
    # whose client is missing cannot "have run", however many prerequisites are configured.
    from concierge.tools.backend_http import HttpBackend

    assert HttpBackend is not None

    if live_search_available():
        assert LIVE_RUN_LEDGER.get("discovery_chain") is True, (
            "a caller token is configured but the discovery chain did not record a run"
        )

    if not live_backend_available():
        assert SKIP_REASON, "the skip must carry a stated reason"
        assert "no running squoot_be" in SKIP_REASON
        return

    assert LIVE_RUN_LEDGER.get("tc002") is True, (
        "a live backend is configured but TC-002 did not record a run - it skipped silently"
    )
    assert LIVE_RUN_LEDGER.get("tc042") is True, (
        "a live backend is configured but TC-042 did not record a run - it skipped silently"
    )
