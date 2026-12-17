"""`search_providers` searches everything within a stated radius, around the caller or a named
area, and tells the model what the SERVER actually searched.

The defect that started this: a caller said "within 5 km" and the request went out with
`radius_km=10.0`. The tool had no radius argument, so no stated distance could ever reach the
backend, and the model had no way to know the search it was describing was twice as wide as the
one the caller asked for. Around it sat three more gaps of the same shape — the search could not
look up a place it now can (`place=`), fetched one page of 20 and presented it as everything, and
said nothing about where it had actually looked. The backend resolves "Newstead" to Newstead,
*Tasmania*; a caller told "nothing within 3 km of Newstead" believes it is their Newstead.

Every test here drives the REAL assembly: the real tool wrapper (`build_tools`), the real
`HttpBackend`, the real `HttpxTransport` and a genuine `httpx.AsyncClient` — only the socket is
replaced, by `httpx.MockTransport`. The assertions read the query string httpx actually built, so
a parameter that is computed and then dropped before the wire fails here.
"""

from __future__ import annotations

import io
import logging
import re
from typing import Any

import httpx
import pytest

from concierge.config import LOCATION_CONFIG_KEY, Settings, get_settings
from concierge.observability.logging import (
    CONVERSATION_BEARING_LOGGERS,
    URL_BEARING_LOGGERS,
    configure_log_hygiene,
)
from concierge.tools import build_tools
from concierge.tools.backend_http import HttpBackend, HttpxTransport
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

BASE_URL = "http://squoot-be.squoot.local:8080"
# Brisbane CBD — the coordinates the live probe used. Distinctive enough to grep a log for.
CALLER_POSITION = (-27.4689, 153.0254)

FORTITUDE_VALLEY = {
    "id": "geonames:6943577",
    "name": "Fortitude Valley",
    "country_code": "AU",
    "admin1_name": "Queensland",
}
BRISBANE_CBD = {
    "id": "geonames:11523822",
    "name": "Brisbane central business district",
    "country_code": "AU",
    "admin1_name": "Queensland",
}
NEWSTEAD_TASMANIA = {
    "id": "geonames:2155392",
    "name": "Newstead",
    "country_code": "AU",
    "admin1_name": "Tasmania",
}


def _row(i: int) -> dict[str, Any]:
    """A search row shaped as the live route answers it — including its own `place_id`, which is
    an identifier no Provider field carries and so must never reach the model either."""
    return {
        "business_id": f"biz_{i}",
        "id": f"loc_{i}",
        "name": f"Salon {i}",
        "distance_km": round(0.4 * i, 2),
        "average_rating": 4.5,
        "review_count": 12,
        "category_name": "Hair",
        "city": "Brisbane",
        "street": f"{i} Ann St",
        "place_id": "geonames:6943577",
        "place_name": "Fortitude Valley",
        "matching_services": [],
    }


def _envelope(
    rows: int, *, cnt: int | None = None, radius_km: float = 3, place: Any = FORTITUDE_VALLEY
) -> dict[str, Any]:
    """The live envelope: `pgs`/`cnt` plus search's own `place` and `radius_km`."""
    return {
        "items": [_row(i) for i in range(rows)],
        "pgs": 1,
        "cnt": rows if cnt is None else cnt,
        "place": place,
        "radius_km": radius_km,
    }


class FakeSquoot:
    """The two routes a search touches, behind a genuine httpx request/response cycle."""

    def __init__(self, *, status: int = 200, body: Any = None) -> None:
        self.status = status
        self.body = _envelope(7) if body is None else body
        self.searches: list[dict[str, str]] = []
        # One-row point lookups asking only which country a position lies in — not searches.
        self.lookups: list[dict[str, str]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/search/businesses":
            params = dict(request.url.params)
            (self.lookups if params.get("page_size") == "1" else self.searches).append(params)
            return httpx.Response(self.status, json=self.body)
        match = re.fullmatch(r"/v1/marketplace/businesses/([^/]+)/profile", request.url.path)
        if match:
            business_id = match.group(1)
            return httpx.Response(
                200,
                json={
                    "business": {"id": business_id, "currency": "AUD"},
                    "location": {
                        "id": business_id.replace("biz_", "loc_"),
                        "timezone": "Australia/Brisbane",
                        "city": "Brisbane",
                        "region": "QLD",
                    },
                    "services": [],
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler))

    @property
    def sent(self) -> dict[str, str]:
        assert len(self.searches) == 1, f"expected one search request, saw {len(self.searches)}"
        return self.searches[0]


def _backend(fake: FakeSquoot, **kwargs: Any) -> HttpBackend:
    return HttpBackend(
        base_url=BASE_URL,
        transport=HttpxTransport(session_factory=fake.client),
        **kwargs,
    )


def _config(location: tuple[float, float] | None = CALLER_POSITION) -> dict[str, Any]:
    configurable: dict[str, Any] = {
        PRINCIPAL_CONFIG_KEY: Principal(user_id="u1", access_token="t"),
        "thread_id": "search-radius-thread",
    }
    if location is not None:
        configurable[LOCATION_CONFIG_KEY] = location
    return {"configurable": configurable}


async def _search(backend: Any, config: dict[str, Any] | None = None, **args: Any) -> str:
    """Invoke the real tool the way the graph does, and return what the MODEL reads — the
    ToolMessage content — rather than the Python value before serialisation."""
    tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}
    message = await tools["search_providers"].ainvoke(
        {"name": "search_providers", "args": args, "id": "call_1", "type": "tool_call"},
        config=config if config is not None else _config(),
    )
    content = message.content
    assert isinstance(content, str)
    return content


# =================================================================================================
# What is SENT — the exact query string, per case
# =================================================================================================


class TestTheRadiusTheCallerStatedIsTheRadiusSent:
    async def test_a_stated_radius_around_the_caller(self) -> None:
        """The incident in one assertion: "within 5 km" goes out as 5, not the default 10."""
        fake = FakeSquoot(body=_envelope(3, radius_km=5, place=BRISBANE_CBD))
        await _search(_backend(fake), radius_km=5)

        assert fake.sent == {
            "page_size": "100",
            "lat": str(CALLER_POSITION[0]),
            "lng": str(CALLER_POSITION[1]),
            "radius_km": "5.0",
            "sort": "distance",
        }

    async def test_a_radius_beyond_the_backend_maximum_is_clamped_not_refused(self) -> None:
        """The route 422s above 100 km. A caller who says "within 200 km" gets the widest search
        there is — and the say-back reports the server's radius, so the clamp is never hidden."""
        fake = FakeSquoot(body=_envelope(3, radius_km=100, place=BRISBANE_CBD))
        content = await _search(_backend(fake), radius_km=250)

        assert fake.sent["radius_km"] == "100.0"
        assert "within 100 km" in content

    @pytest.mark.parametrize("stated", [0, -3])
    async def test_a_non_positive_radius_is_treated_as_not_stated(self, stated: float) -> None:
        """Zero or negative is a 422 on the wire; it degrades to the default instead."""
        fake = FakeSquoot(body=_envelope(3, radius_km=10, place=BRISBANE_CBD))
        await _search(_backend(fake, default_search_radius_km=10.0), radius_km=stated)

        assert fake.sent["radius_km"] == "10.0"


class TestTheDefaultRadiusComesFromSettings:
    """Through `_build_backend()` — the function the service actually calls — so the setting is
    proved to reach the request, not merely to exist on `Settings`."""

    @pytest.fixture(autouse=True)
    def _real_backend(self, monkeypatch: pytest.MonkeyPatch) -> FakeSquoot:
        fake = FakeSquoot(body=_envelope(3, radius_km=7.5, place=BRISBANE_CBD))
        real_client = httpx.AsyncClient
        # HttpxTransport builds its own `httpx.AsyncClient()` when no factory is given, which is
        # the path `_build_backend` takes. Only the socket is swapped.
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda *a, **k: real_client(transport=httpx.MockTransport(fake.handler)),
        )
        monkeypatch.setenv("CONCIERGE_USE_STUB_TOOLS", "false")
        monkeypatch.setenv("CONCIERGE_BACKEND_BASE_URL", BASE_URL)
        get_settings.cache_clear()
        self.fake = fake
        yield fake
        get_settings.cache_clear()

    @staticmethod
    def _built() -> Any:
        from concierge.api import _build_backend

        backend = _build_backend()
        assert isinstance(backend, HttpBackend)
        return backend

    async def test_the_configured_default_is_sent_when_no_radius_is_stated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CONCIERGE_SEARCH_DEFAULT_RADIUS_KM", "7.5")
        await _search(self._built())

        assert self.fake.sent["radius_km"] == "7.5"
        assert self.fake.sent["sort"] == "distance"

    async def test_unset_the_default_is_five(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("CONCIERGE_SEARCH_DEFAULT_RADIUS_KM", raising=False)
        await _search(self._built())

        assert self.fake.sent["radius_km"] == "5.0"

    @pytest.mark.parametrize("bad", ["banana", "", "0", "-5", "250", "nan", "inf"])
    async def test_a_bad_setting_degrades_to_five_and_never_fails_startup(
        self, monkeypatch: pytest.MonkeyPatch, bad: str
    ) -> None:
        monkeypatch.setenv("CONCIERGE_SEARCH_DEFAULT_RADIUS_KM", bad)
        await _search(self._built())

        assert self.fake.sent["radius_km"] == "5.0"


class TestANamedAreaIsSentAsAPlace:
    async def test_an_area_is_sent_as_place_and_never_with_the_callers_position(self) -> None:
        """The route takes exactly ONE origin; lat/lng alongside place is a 422. The caller asked
        about somewhere else, so their own position is not sent at all — and no radius either,
        so the place's own default (a suburb is narrower than a city) applies."""
        fake = FakeSquoot()
        await _search(_backend(fake), area="Fortitude Valley")

        assert fake.sent == {"page_size": "100", "place": "Fortitude Valley"}

    async def test_an_area_with_a_stated_radius_sends_both(self) -> None:
        fake = FakeSquoot(body=_envelope(2, radius_km=2))
        await _search(_backend(fake), area="Fortitude Valley", radius_km=2)

        assert fake.sent == {"page_size": "100", "place": "Fortitude Valley", "radius_km": "2.0"}

    async def test_the_backend_itself_never_sends_two_origins(self) -> None:
        """Each layer holds the one-origin rule on its own. The tool never hands the position
        over with an area (below), and the client refuses to combine them even if one did — a
        direct capability caller must not be able to produce the 422 either."""
        fake = FakeSquoot()
        await _backend(fake).search_providers(
            Principal(user_id="u1", access_token="t"),
            "",
            None,
            near=CALLER_POSITION,
            area="Fortitude Valley",
        )

        assert fake.sent == {"page_size": "100", "place": "Fortitude Valley"}

    async def test_the_tool_does_not_hand_the_position_over_with_an_area(self) -> None:
        """The position is caller data; a search about somewhere else has no use for it, so it
        does not leave the tool — not merely gets dropped further down."""
        from concierge.tools.backend import StubBackend

        seen: dict[str, Any] = {}

        class _Recording(StubBackend):
            async def search_providers(self, *args: Any, **kwargs: Any) -> list:
                seen["near"] = args[3] if len(args) > 3 else kwargs.get("near")
                seen["area"] = kwargs.get("area")
                return []

        tools = {t.name: t for t in build_tools(_Recording(), handle_store=InMemoryHandleStore())}
        await tools["search_providers"].ainvoke({"area": "Fortitude Valley"}, config=_config())

        assert seen == {"near": None, "area": "Fortitude Valley"}

    async def test_a_business_name_inside_an_area_rides_as_q(self) -> None:
        fake = FakeSquoot(body=_envelope(0))
        await _search(_backend(fake), query="Kwikcuts", area="Fortitude Valley")

        assert fake.sent == {"page_size": "100", "q": "Kwikcuts", "place": "Fortitude Valley"}


# =================================================================================================
# What the model is TOLD — the say-back
# =================================================================================================


class TestTheSayBackIsWhatTheServerSearched:
    async def test_it_states_the_resolved_place_region_radius_and_total(self) -> None:
        """Seven venues, five enriched and listed — the model must know there are seven."""
        fake = FakeSquoot(body=_envelope(7, radius_km=3, place=FORTITUDE_VALLEY))
        content = await _search(_backend(fake), area="fortitude valley")

        assert "Found 7 venues within 3 km of Fortitude Valley, Queensland." in content
        assert "the 5 top-ranked" in content

    async def test_the_place_identifier_never_reaches_the_model(self) -> None:
        """INV-003. The envelope's `place.id` and each row's `place_id` are `geonames:` ids —
        identifiers with no business crossing the vendor boundary, and not on the handle list."""
        fake = FakeSquoot(body=_envelope(7, radius_km=3, place=FORTITUDE_VALLEY))
        content = await _search(_backend(fake), area="Fortitude Valley")

        assert "geonames:" not in content
        assert "6943577" not in content

    async def test_it_reports_the_server_answer_not_what_was_sent(self) -> None:
        """Asked for "Newstead", the backend searched Newstead, TASMANIA. The say-back names the
        region the server resolved, and the radius it applied (its 3 km suburb default) — the one
        thing that lets the model catch the wrong Newstead before speaking."""
        fake = FakeSquoot(body=_envelope(0, radius_km=3, place=NEWSTEAD_TASMANIA))
        content = await _search(_backend(fake), area="Newstead")

        assert "Found 0 venues within 3 km of Newstead, Tasmania." in content

    async def test_around_the_caller_it_says_nearest_and_never_echoes_the_coordinates(
        self,
    ) -> None:
        fake = FakeSquoot(body=_envelope(10, radius_km=10, place=BRISBANE_CBD))
        content = await _search(_backend(fake))

        assert (
            "Found 10 venues within 10 km of the caller's position "
            "(near Brisbane central business district, Queensland)."
        ) in content
        assert "the 5 nearest" in content
        assert str(CALLER_POSITION[0]) not in content
        assert str(CALLER_POSITION[1]) not in content

    async def test_the_total_is_the_servers_count_not_the_rows_on_the_page(self) -> None:
        """`cnt` counts every page; one page of 100 must not be reported as all there is."""
        fake = FakeSquoot(body=_envelope(100, cnt=140, radius_km=50, place=BRISBANE_CBD))
        content = await _search(_backend(fake), radius_km=50)

        assert "Found 140 venues within 50 km" in content

    async def test_an_empty_radius_is_reported_as_empty_within_it_and_never_widened(
        self,
    ) -> None:
        """Nothing within 10 km is not nothing at all — and the tool must not quietly go wider."""
        fake = FakeSquoot(body=_envelope(0, radius_km=10, place=BRISBANE_CBD))
        content = await _search(_backend(fake))

        assert "Found 0 venues within 10 km" in content
        assert "search wider only after telling them" in content
        assert len(fake.searches) == 1, "the tool searched again, wider, without being asked"


# =================================================================================================
# A place the backend does not know
# =================================================================================================


class TestAnUnrecognisedPlaceIsItsOwnAnswer:
    async def test_it_is_refused_as_an_unknown_place(self) -> None:
        """Verified live: `place=Newstead, Brisbane` → 422 `{"error":"place not recognized"}`.
        Never "nothing there" (it was not searched) and never "try again" (nothing is down)."""
        fake = FakeSquoot(status=422, body={"error": "place not recognized"})
        content = await _search(_backend(fake), area="Newstead, Brisbane")

        assert "couldn't find a place called 'Newstead, Brisbane'" in content
        assert "ask the caller for a nearby suburb or city" in content
        assert "try again" not in content
        assert "reported an error" not in content

    async def test_any_other_rejection_keeps_the_existing_taxonomy(self) -> None:
        """Only `place not recognized` is special. A different 422 is still an error."""
        fake = FakeSquoot(
            status=422, body={"error": "radius_km must not exceed the configured maximum"}
        )
        content = await _search(_backend(fake), area="Fortitude Valley")

        assert "reported an error" in content
        assert "couldn't find a place" not in content


# =================================================================================================
# The caller's position never reaches a log line
# =================================================================================================


@pytest.fixture
def _restore_logging():
    """Leave every logger this touches — and loguru's sinks — as found."""
    names = ("", *CONVERSATION_BEARING_LOGGERS, *URL_BEARING_LOGGERS)
    saved = {name: logging.getLogger(name).level for name in names}
    yield
    for name, level in saved.items():
        logging.getLogger(name).setLevel(level)
    try:
        from loguru import logger as loguru_logger
    except ImportError:  # pragma: no cover - only without the voice extra
        return
    loguru_logger.remove()
    loguru_logger.add(__import__("sys").stderr, level="DEBUG")


async def _logged_during_a_search(*, hygiene: str | None) -> str:
    """Everything any stdlib logger emitted while the real client searched near the caller.

    The HTTP loggers are reset to NOTSET and the root opened to DEBUG first, so the ONLY thing
    that can keep the URL out of the log is the pinning under test — an ambient root level of
    WARNING would otherwise hide it for free and prove nothing.
    """
    for name in URL_BEARING_LOGGERS:
        logging.getLogger(name).setLevel(logging.NOTSET)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    if hygiene is not None:
        configure_log_hygiene(hygiene)
    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    handler.setLevel(logging.DEBUG)
    root.addHandler(handler)
    try:
        fake = FakeSquoot(body=_envelope(3, radius_km=10, place=BRISBANE_CBD))
        await _search(_backend(fake))
        assert "lat" in fake.sent, "the search did not go out with the caller's position"
    finally:
        root.removeHandler(handler)
    return buffer.getvalue()


@pytest.mark.usefixtures("_restore_logging")
class TestTheCallersPositionIsNeverLogged:
    async def test_positive_control_httpx_logs_the_url_with_the_coordinates(self) -> None:
        """The premise: httpx's INFO request line carries the full URL, lat/lng included. If a
        future httpx stops doing this, this fails and the pin can be revisited."""
        logged = await _logged_during_a_search(hygiene=None)
        assert str(CALLER_POSITION[0]) in logged

    @pytest.mark.parametrize("app_level", ["INFO", "DEBUG"])
    async def test_a_search_does_not_log_the_coordinates(self, app_level: str) -> None:
        """At the default level and at the DEBUG local dev runs on deliberately."""
        logged = await _logged_during_a_search(hygiene=app_level)
        assert str(CALLER_POSITION[0]) not in logged
        assert str(CALLER_POSITION[1]) not in logged


def test_the_setting_binds_its_documented_env_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """An env var only exists if a Settings field reads it — the name Terraform would inject."""
    monkeypatch.setenv("CONCIERGE_SEARCH_DEFAULT_RADIUS_KM", "4")
    assert Settings().search_default_radius_km == 4.0
