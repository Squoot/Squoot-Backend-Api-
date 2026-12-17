"""Venue logos on chat cards (`concierge-ask-first-booking` FR-013, INV-003).

The search route returns each row's ``logo`` (``{"id", "url", "variants": [{"name": "thumb",
"url", ...}]}`` on dev, 2026-12-01), the catalog's VenueList row takes ``logoUrl`` (https only),
and the app draws it. The URL carries the business id, so it reaches the model only as a handle
and is resolved back for the card alone.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from concierge.config import LOCATION_CONFIG_KEY
from concierge.tools import build_tools
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._a2ui import card_kinds, components
from .test_agent_ui_cards import _actions
from .test_ask_first_booking import (
    BLADE,
    KWIK,
    OpeningsBackend,
    _app_turn,
    _find_then_say,
    _price,
    at,
)
from .test_backend_http_search import (
    CALLER,
    FakeBackendTransport,
    _http_backend,
    _profile_body,
    _search_row,
)

HTTPS = "https://cdn.example.test/business/0d8f/logo.png"
THUMB = "https://cdn.example.test/business/0d8f/logo-thumb.png"


def _row(logo: Any) -> dict[str, Any]:
    row = _search_row("biz_a", "Tester Salon")
    if logo is None:
        row.pop("logo")
    else:
        row["logo"] = logo
    return row


@pytest.mark.parametrize(
    ("logo", "expected"),
    [
        ({"id": "img", "url": HTTPS, "variants": [{"name": "thumb", "url": THUMB}]}, THUMB),
        ({"id": "img", "url": HTTPS, "variants": []}, HTTPS),
        (HTTPS, HTTPS),
        ({"id": "img", "url": "http://cdn.example.test/logo.png", "variants": []}, None),
        ("http://cdn.example.test/logo.png", None),
        (
            {"id": "img", "url": HTTPS, "variants": [{"name": "thumb", "url": "http://x/t.png"}]},
            HTTPS,
        ),
        (None, None),
        ("", None),
        ({"id": "img"}, None),
    ],
)
async def test_tc017_the_search_rows_https_logo_is_carried(logo: Any, expected: str | None) -> None:
    transport = FakeBackendTransport(
        search_body=[_row(logo)],
        profiles={"biz_a": _profile_body("biz_a", location_id="loc_a", timezone="UTC")},
    )

    [provider] = await _http_backend(transport).search_providers(CALLER, "salon", None)

    assert provider.logo_url == expected


def _with_logos(backend: OpeningsBackend, logos: dict[str, str | None]) -> OpeningsBackend:
    backend.venues = [
        (provider.model_copy(update={"logo_url": logos.get(provider.name)}), menu, times)
        for provider, menu, times in backend.venues
    ]
    return backend


def _two() -> OpeningsBackend:
    return OpeningsBackend(
        [
            (BLADE, [_price("Classic Cut", 45)], {"Classic Cut": [at(12, 15)]}),
            (KWIK, [_price("Kwik Cut", 30)], {"Kwik Cut": [at(11, 30)]}),
        ]
    )


def _rows(events: list) -> dict[str, dict[str, Any]]:
    [action] = _actions(events)
    [root] = [c for c in components(action) if c["id"] == "root"]
    assert root["component"] == "VenueList"
    return {row["name"]: row for row in root["venues"]}


def test_tc017_a_browse_venue_list_row_carries_its_https_logo_only() -> None:
    backend = _with_logos(_two(), {"Blade & Bone": HTTPS, "Kwik Cuts": None})
    search = {"name": "search_providers", "args": {"query": ""}, "id": "c_s", "type": "tool_call"}

    rows = _rows(_app_turn(backend, [AIMessage(content="", tool_calls=[search]), AIMessage("Ok.")]))

    assert rows["Blade & Bone"]["logoUrl"] == HTTPS
    assert "logoUrl" not in rows["Kwik Cuts"]


def test_tc017_an_openings_venue_list_row_carries_its_https_logo() -> None:
    backend = _with_logos(_two(), {"Blade & Bone": HTTPS, "Kwik Cuts": "http://plain.test/l.png"})

    rows = _rows(_app_turn(backend, _find_then_say()))

    assert rows["Blade & Bone"]["logoUrl"] == HTTPS
    assert "logoUrl" not in rows["Kwik Cuts"], "an http logo is never sent"


def test_tc017_the_service_buttons_show_the_venue_logo() -> None:
    menu = [_price("Classic Cut", 45), _price("Skin Fade", 55)]
    backend = OpeningsBackend(
        [(BLADE, menu, {"Classic Cut": [at(12, 15)], "Skin Fade": [at(12, 30)]})]
    )
    _with_logos(backend, {"Blade & Bone": HTTPS})

    events = _app_turn(backend, _find_then_say())

    actions = _actions(events)
    assert card_kinds(actions) == ["Card"]
    images = [c for c in components(actions[0]) if c["component"] == "Image"]
    assert [image["url"] for image in images] == [HTTPS]


async def test_tc018_the_logo_reaches_the_model_only_as_a_handle() -> None:
    """INV-003: a logo URL carries the business id; the model sees a handle in its place."""
    backend = _with_logos(_two(), {"Blade & Bone": HTTPS})
    tool = next(
        t for t in build_tools(backend, InMemoryHandleStore()) if t.name == "search_providers"
    )
    config = {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: Principal(user_id="u1"),
            "thread_id": "u1:logo",
            LOCATION_CONFIG_KEY: (-27.47, 153.02),
        }
    }

    result = await tool.ainvoke({"query": "Blade"}, config=config)

    text = json.dumps(result)
    assert HTTPS not in text
    assert "logo_url" in text
