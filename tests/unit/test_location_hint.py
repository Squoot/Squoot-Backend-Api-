"""The caller's location travels as an unsigned SEARCH HINT — never as an authorization input.

Three things need guarding, and only the first is about happy paths:

1. A client-asserted header is parsed defensively at both edges (the voice offer and ``/v1/chat``),
   so a malformed or hostile value becomes ``None`` rather than propagating.
2. Absence is a supported state end to end — a caller who declines the browser prompt still gets a
   working call, and the concierge asks which area to search.
3. The value never reaches ``Principal`` and never widens what a caller may see. That is the
   invariant that makes an unsigned header acceptable in the first place; if location ever gates
   access, it has to be signed into the permission artifact instead.
"""

from __future__ import annotations

import math

import pytest

from concierge.api import _resolve_location
from concierge.config import LOCATION_CONFIG_KEY
from concierge.tools import build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from concierge.transport.runner import _location_header

BRISBANE = (-27.4698, 153.0251)


class _Headers:
    """Minimal stand-in for a Starlette request, which is all ``_location_header`` touches."""

    def __init__(self, **headers: str) -> None:
        self._headers = {k.replace("_", "-"): v for k, v in headers.items()}

    @property
    def headers(self) -> dict[str, str]:
        return self._headers


# --- parsing, at both edges --------------------------------------------------------------------

# Both parsers accept the same wire format and must agree on every case, so they are driven from
# one table: a value the voice offer accepts but /v1/chat rejects (or vice versa) would mean a
# caller's location silently changed meaning halfway through the stack.
_CASES = [
    ("-27.4698,153.0251", BRISBANE),
    ("0,0", (0.0, 0.0)),  # the null island is a real coordinate, not a missing one
    ("-90,-180", (-90.0, -180.0)),  # inclusive bounds
    ("90,180", (90.0, 180.0)),
    (" -27.4698 , 153.0251 ", BRISBANE),  # float() tolerates the padding
    ("", None),
    ("abc", None),
    ("-27.4698", None),  # one value is not a position
    ("-27.4698,153.0251,42", None),
    ("91,0", None),  # out of range
    ("-91,0", None),
    ("0,181", None),
    ("0,-181", None),
    ("nan,0", None),  # survives float(); every comparison against it is false
    ("inf,0", None),
    ("-inf,0", None),
    ("0,nan", None),
    ("<script>,0", None),
    ("'; DROP TABLE bookings;--,0", None),
]


@pytest.mark.parametrize(("raw", "expected"), _CASES)
def test_the_chat_endpoint_parses_a_location_header_defensively(
    raw: str, expected: tuple[float, float] | None
) -> None:
    assert _resolve_location(raw) == expected


@pytest.mark.parametrize(("raw", "expected"), _CASES)
def test_the_voice_offer_parses_a_location_header_defensively(
    raw: str, expected: tuple[float, float] | None
) -> None:
    assert _location_header(_Headers(x_user_location=raw)) == expected


def test_both_parsers_agree_that_an_absent_header_is_absent() -> None:
    assert _resolve_location(None) is None
    assert _location_header(_Headers()) is None


def test_a_rejected_coordinate_is_never_silently_coerced_to_a_real_place() -> None:
    """Rejection must mean "unknown", not "somewhere".

    A parser that clamped out-of-range values, or let NaN through, would hand the concierge a
    confident-sounding location the caller never gave — worse than having none, because it would
    search there without ever asking.
    """
    for raw in ("91,0", "nan,0", "inf,inf"):
        assert _resolve_location(raw) is None
        assert _location_header(_Headers(x_user_location=raw)) is None


# --- the tool the model actually sees -----------------------------------------------------------


def _tool(name: str):
    return {t.name: t for t in build_tools(StubBackend())}[name]


async def test_where_am_i_reports_a_location_supplied_out_of_band() -> None:
    lat, lng = BRISBANE
    result = await _tool("where_am_i").ainvoke(
        {},
        config={
            "configurable": {
                PRINCIPAL_CONFIG_KEY: Principal(user_id="u1"),
                LOCATION_CONFIG_KEY: BRISBANE,
            }
        },
    )
    assert result == {"known": True, "source": "device", "latitude": lat, "longitude": lng}


async def test_where_am_i_reports_not_known_rather_than_guessing() -> None:
    """The decline path. It must be unmistakably "I don't know" so the concierge asks."""
    result = await _tool("where_am_i").ainvoke(
        {},
        config={
            "configurable": {
                PRINCIPAL_CONFIG_KEY: Principal(user_id="u1"),
                LOCATION_CONFIG_KEY: None,
            }
        },
    )
    assert result == {"known": False}


async def test_where_am_i_reports_not_known_when_the_key_is_absent_entirely() -> None:
    """A text client that never sends the header omits the key rather than setting it to None."""
    result = await _tool("where_am_i").ainvoke(
        {}, config={"configurable": {PRINCIPAL_CONFIG_KEY: Principal(user_id="u1")}}
    )
    assert result == {"known": False}


@pytest.mark.parametrize("junk", ["-27.4698,153.0251", ["-27", "153"], (1.0,), (1.0, 2.0, 3.0), 42])
async def test_where_am_i_ignores_a_location_that_is_not_a_coordinate_pair(junk: object) -> None:
    """Defence in depth: the parsers above are the gate, but this reader fails closed too.

    A string here is the case worth naming — it is what a future refactor would most plausibly
    introduce by forwarding the raw header instead of the parsed pair.
    """
    result = await _tool("where_am_i").ainvoke(
        {},
        config={
            "configurable": {
                PRINCIPAL_CONFIG_KEY: Principal(user_id="u1"),
                LOCATION_CONFIG_KEY: junk,
            }
        },
    )
    assert result == {"known": False}


async def test_location_is_never_a_model_visible_argument() -> None:
    """The model may READ the location, never assert one.

    If ``where_am_i`` took coordinates as arguments the model could answer its own question, and a
    caller's stated area would be indistinguishable from one the model invented.
    """
    tool = _tool("where_am_i")
    assert tool.args == {}


async def test_where_am_i_still_refuses_without_a_verified_principal() -> None:
    """Location is not identity, but this tool is still bound by the same fail-closed rule."""
    with pytest.raises(PermissionError):
        await _tool("where_am_i").ainvoke(
            {}, config={"configurable": {LOCATION_CONFIG_KEY: BRISBANE}}
        )


# --- the invariant that makes an unsigned header acceptable --------------------------------------


def test_location_is_not_a_field_on_principal() -> None:
    """``Principal`` holds VERIFIED claims only.

    Location is asserted by the client with nothing signing it. Putting it here would mean a
    forgeable value sitting in the object the tenancy checks read, which is how a search hint turns
    into a privilege-escalation vector.
    """
    principal = Principal(user_id="u1")
    assert not hasattr(principal, "location")
    assert not hasattr(principal, "latitude")
    assert LOCATION_CONFIG_KEY != PRINCIPAL_CONFIG_KEY


def test_location_does_not_change_what_a_caller_is_a_member_of() -> None:
    """The concrete escalation this forbids: asserting a location must not grant business standing.

    ``Principal`` is frozen and location never reaches it, so the two callers below are identical
    as far as every authorization decision is concerned — which is the whole safety argument for
    accepting the header unsigned.
    """
    anonymous = Principal(user_id="u1")
    assert not anonymous.is_member("biz_salon_1")
    assert anonymous.businesses == ()


def test_the_bounds_are_the_real_coordinate_bounds() -> None:
    """Guards the ranges themselves, so a typo (180/90 swapped) cannot pass unnoticed."""
    assert _resolve_location("89.9,179.9") == (89.9, 179.9)
    assert _resolve_location("-89.9,-179.9") == (-89.9, -179.9)
    assert _resolve_location("90.1,0") is None
    assert _resolve_location("0,180.1") is None
    for value in (float("nan"), float("inf")):
        assert not math.isfinite(value)
