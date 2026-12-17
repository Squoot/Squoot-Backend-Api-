"""Refusal text is a vendor-bound path too (INV-003, FR-017).

The handle layer substitutes identifiers on every *successful* tool result. It does not touch the
failure branch: each wrapper in ``tools/__init__.py`` ends its ``except`` with ``return str(exc)``,
and that string goes to the model exactly as a result does — then sits in the message history and
is replayed to the vendor on every later turn.

An audit found this was a live leak, not a hypothetical one. The model held a handle, passed it
back correctly, the handle resolved correctly, and the refusal handed back
``"biz_salon_1 has locations loc_bne_valley, loc_dxb_marina — ask which"`` — one real business id
and two real location ids. The whole boundary defeated in one turn, on ordinary stub data, with the
suite green.

The gap was in the detector's *corpus*, not its collector: ``test_vendor_boundary_end_to_end.py``
drives one all-successful conversation, so no refusal string was ever examined. These tests close
that by driving the refusals themselves.

The fix is upstream, in ``tools/backend.py``: refusal messages name nothing. That is also the right
layer — a raw id in a refusal is not merely a leak but useless to the model, which holds only
handles and cannot act on a raw id anyway. These tests pin it there.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

import pytest

from concierge.config import LOCATION_CONFIG_KEY
from concierge.tools import build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

USER = Principal(user_id="u_refusal", display_name="Ann")
NOW = datetime(2026, 3, 2, 9, 0, tzinfo=UTC)
THREAD = "u_refusal:s1"

# Real identifiers the stub holds. None of these may appear in anything the model is handed.
REAL_IDENTIFIERS = ("biz_salon_1", "loc_bne_valley", "loc_dxb_marina")
CALLER_POSITION = (-27.4698, 153.0251)


def _config() -> dict:
    # A located caller: a search with no name needs somewhere to search around, and one with
    # neither a position nor an area is refused before anything is sent.
    return {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: USER,
            "thread_id": THREAD,
            LOCATION_CONFIG_KEY: CALLER_POSITION,
        }
    }


def _tools() -> dict:
    return {t.name: t for t in build_tools(StubBackend(now=NOW))}


def _assert_names_no_identifier(text: str) -> None:
    leaked = [value for value in REAL_IDENTIFIERS if value in text]
    assert not leaked, f"refusal text handed the model real identifier(s) {leaked}: {text!r}"


async def test_multi_location_refusal_names_no_identifier() -> None:
    """The reproducer from the audit: search, then ask for availability at the result.

    ``biz_salon_1`` is the first search result and has two locations, so an availability call
    without a ``location_id`` refuses — which is correct. What it must not do is say which
    locations, by id.
    """
    tools = _tools()
    config = _config()

    found = await tools["search_providers"].ainvoke({"query": ""}, config=config)
    handle = found[0]["business_id"]
    assert handle.startswith("h_"), "precondition: the model is handed a handle, not a real id"

    refusal = await tools["get_availability"].ainvoke(
        {
            "business_id": handle,
            "service": "Men's Haircut",
            "date_from": NOW,
            "date_to": NOW + timedelta(days=7),
        },
        config=config,
    )

    assert isinstance(refusal, str), "precondition: this call refuses rather than returning slots"
    _assert_names_no_identifier(refusal)
    # Still actionable — a refusal that says nothing useful trades one defect for another.
    assert "ask" in refusal


async def test_the_detector_would_catch_the_leak_it_missed() -> None:
    """Positive control. An absence assertion whose detector cannot fire proves nothing, and the
    real detector missed exactly this string, so prove this one would not.
    """
    leaky = "biz_salon_1 has locations loc_bne_valley, loc_dxb_marina — ask which"
    with pytest.raises(AssertionError) as caught:
        _assert_names_no_identifier(leaky)
    assert "biz_salon_1" in str(caught.value)


async def test_unknown_hold_refusal_names_no_identifier() -> None:
    """The ``hold_id`` refusals reach a vendor too, via the confirm node's own ``str(exc)``."""
    backend = StubBackend(now=NOW)
    from concierge.tools.backend import BackendError

    with pytest.raises(BackendError) as refusal:
        await backend.confirm_hold(USER, "hold_does_not_exist", "idem_1")

    message = str(refusal.value)
    assert "hold_does_not_exist" not in message, (
        f"refusal named the hold id back to the model: {message!r}"
    )
    assert "propose it again" in message


async def test_unknown_location_refusal_names_no_identifier() -> None:
    backend = StubBackend(now=NOW)
    from concierge.tools.backend import BackendError

    with pytest.raises(BackendError) as refusal:
        await backend.location_timezone("loc_not_a_real_location")

    assert "loc_not_a_real_location" not in str(refusal.value)


# ---------------------------------------------------------------------------
# A pattern sweep, not a list of known strings.
#
# Every test above asserts that ONE refusal omits identifiers someone thought to enumerate. That is
# how the first two leaks were fixed and how a third survived anyway: `get_availability` refused
# with "biz_salon_1 does not offer 'haircut'" on every search result, and `booking_timezone` named
# an unknown booking_ref, because neither string was in anybody's list.
#
# So this sweep asserts the SHAPE instead. Any `biz_`/`loc_`/`svc_`/`stf_`/`hold_`/`bk_` token in
# text bound for the model fails, whatever value it holds and whoever adds the refusal later. A
# handle (`h_...`) is deliberately fine — that is the substituted form the boundary produces.
# ---------------------------------------------------------------------------

_RAW_IDENTIFIER = re.compile(r"\b(?:biz|loc|svc|stf|hold|bk)_[a-z0-9_]+", re.IGNORECASE)


def _assert_shape_is_clean(message: str, what: str) -> None:
    found = _RAW_IDENTIFIER.findall(message)
    assert not found, f"{what} put raw identifier(s) {found} in vendor-bound text: {message!r}"


async def test_no_refusal_from_any_read_tool_carries_an_identifier_shape() -> None:
    """Drive every read tool into its refusals and sweep each message for identifier shapes.

    This is the test that would have caught all three leaks, including the two that reached the
    model through paths no enumerated list covered.
    """
    tools = _tools()
    config = _config()

    results = await tools["search_providers"].ainvoke({"query": ""}, config)
    assert results, "stub returned no providers — this sweep would be vacuous"

    for row in results:
        availability = await tools["get_availability"].ainvoke(
            {
                "business_id": row["business_id"],
                "service": "a service nobody offers",
                "date_from": "2026-03-03",
                "date_to": "2026-03-03",
            },
            config,
        )
        _assert_shape_is_clean(str(availability), "get_availability refusal")

        pricing = await tools["get_service_pricing"].ainvoke(
            {"business_id": row["business_id"], "service": "a service nobody offers"}, config
        )
        _assert_shape_is_clean(str(pricing), "get_service_pricing refusal")

    for bad in ("biz_not_real", "h_0000000000000000"):
        refusal = await tools["get_availability"].ainvoke(
            {
                "business_id": bad,
                "service": "haircut",
                "date_from": "2026-03-03",
                "date_to": "2026-03-03",
            },
            config,
        )
        _assert_shape_is_clean(str(refusal), f"get_availability refusal for {bad}")


async def test_hold_timezone_refusal_names_no_identifier() -> None:
    """The hold-timezone "not a known booking" refusal named the ``booking_ref`` straight back.

    ``booking_ref`` is on ``IDENTIFIER_FIELDS``, so naming it here defeated the same boundary the
    success path substitutes at. This refusal reaches the model through a hold tool's ``str(exc)``
    exactly as the others do.
    """
    backend = StubBackend(now=NOW)
    from concierge.tools.backend import BackendError, HoldAction

    with pytest.raises(BackendError) as refusal:
        await backend._hold_timezone(
            HoldAction.RESCHEDULE,
            business_id=None,
            booking_ref="bk_not_a_real_booking",
            location_id=None,
        )

    message = str(refusal.value)
    assert "bk_not_a_real_booking" not in message
    _assert_shape_is_clean(message, "hold timezone refusal")
    assert "look up the booking first" in message
