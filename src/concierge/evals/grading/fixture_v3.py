"""The golden set v3 world (the workbook's Fixtures sheet) as a stub backend, for ``--golden v3``.

Only golden runs build it (``run.py::stub_environment`` reads a scenario's ``golden`` reference);
every other scenario keeps :class:`~concierge.tools.backend.StubBackend` and the
``GOLDEN_SET_NOW`` clock it was authored against, so no existing assertion moves.

What it changes, where the Fixtures sheet is cheap to follow (``companions/grading.md`` § 5):

- the clock: Fri 17 Jul 2026 10:00 Brisbane (:data:`V3_NOW`);
- Sharp & Co: staff Marcus and Jade, the sheet's menu and its exact slots (no grid), one
  Brisbane location; QuickClips in Fortitude Valley with its slots including today 10:30; the
  Newstead Barber Lounge; Mayfair Cuts in Soho at £45 with Tue 28 Jul slots;
- Valley Dental (two sites, Fortitude Valley and the CBD, Mon 20 Jul 10:00 and 14:00) and Kneaded
  Massage (New Farm, 60 min $110, no slots listed): found only by their category or their name,
  so a hair search answers exactly as before;
- ratings 4.8 / 4.1 / 4.6 / 4.7;
- history: the stub's own past visit moves to three weeks ago, so with the two the scenarios seed
  the caller has three visits with Marcus, the last three weeks back;
- the stub's other customer's booking (SQ_0999) moves to Wednesday, a day Sharp & Co sells
  nothing, so it never takes a slot the sheet lists as free;
- a time another customer holds is not offered, as the stub's own availability leaves it out.

A case's own seed (``seeds.py``, ``golden/v3/seeds/<CASE-ID>.json``) is applied on top by
:func:`backend_for`, :func:`now_for` and :func:`caller_for`, for that case only.

A seed may also plant a placeholder venue the owner approved (``businesses``, 2026-12-12): Harbour
Cuts for LT-06 and Bondi Body Works for LT-09, both in Sydney; Gloss Hair Studio, a colour salon
in Fortitude Valley, for BK-15; Eagle Lane Barbers in the Brisbane CBD for LT-05. Only that case's
run has it, and only a search in its city or suburb, or for its name, finds it (and, for one marked
``nearby``, a search near the caller) (:meth:`add_placeholder_business`). A seed's ``locations``
moves a site for that case only (:meth:`move_location`, CL-06's 20 minute drive).

What it does not do (still fixture_only or capability in ``RUNNABILITY.md``): review counts,
deposits and prepayment, the trades, cards.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from concierge.evals.grading import seeds
from concierge.tools.backend import (
    StubBackend,
    _as_local,
    _fold,
    resolve_coverage_country,
    resolve_taxonomy_name,
)
from concierge.tools.contracts import (
    CategoryEntry,
    CoverageCity,
    CoverageCountry,
    Hold,
    HoldAction,
    Provider,
    ServicePrice,
    Slot,
    Taxonomy,
    WaitlistEntry,
    WaitlistStatus,
    is_no_staff_preference,
)
from concierge.tools.principal import Principal
from concierge.tools.refusals import staff_name_miss

#: Fri 17 Jul 2026, 10:00 Australia/Brisbane.
V3_NOW = datetime(2026, 7, 17, 0, 0, tzinfo=UTC)

#: Every bookable slot of the v3 world: business -> local date -> (time, staff or None).
V3_SLOTS: dict[str, dict[str, tuple[tuple[str, str | None], ...]]] = {
    "biz_salon_1": {
        "2026-07-20": (
            ("09:00", "Marcus"),
            ("10:00", "Jade"),
            ("11:00", "Marcus"),
            ("14:00", "Jade"),
            ("15:00", "Marcus"),
            ("16:00", "Marcus"),
            ("17:00", "Marcus"),
        ),
        "2026-07-21": (("11:00", "Marcus"), ("16:00", "Marcus")),
        "2026-07-24": (
            ("11:00", "Marcus"),
            ("11:45", "Marcus"),
            ("12:30", "Marcus"),
            ("12:30", "Jade"),
            ("13:00", "Marcus"),
            ("15:00", "Marcus"),
        ),
    },
    "biz_salon_2": {
        "2026-07-17": (("10:30", None),),
        "2026-07-18": (("14:00", None),),
        "2026-07-20": (("13:00", None), ("15:00", None), ("16:30", None)),
        "2026-07-24": (("11:00", None), ("13:00", None)),
    },
    "biz_salon_3": {
        "2026-07-18": (("15:30", None),),
        "2026-07-24": (("12:00", None),),
    },
    "biz_salon_4": {
        "2026-07-28": (("10:00", None), ("14:00", None)),
    },
}
#: The Fixtures sheet's other businesses' slots, in the same shape (kept apart from the salons'
#: table, which the runnability rules and the tool-path tests read as the hair world).
V3_OTHER_SLOTS: dict[str, dict[str, tuple[tuple[str, str | None], ...]]] = {
    "biz_dent_1": {
        "2026-07-20": (("10:00", None), ("14:00", None)),
    },
}
#: The site of each slot of a business with more than one: (business, date, time) -> location.
V3_SLOT_SITES: dict[tuple[str, str, str], str] = {
    ("biz_dent_1", "2026-07-20", "10:00"): "loc_dent_valley",
    ("biz_dent_1", "2026-07-20", "14:00"): "loc_dent_cbd",
}
_STAFF_IDS = {"Marcus": 1, "Jade": 2}
#: Who works where, as the Fixtures sheet names them: a staff name off the roster is refused, as
#: Go refuses it (``backend_http._parse_service_staff``). A business not listed takes any name.
V3_ROSTERS: dict[str, tuple[str, ...]] = {"biz_salon_1": ("Marcus", "Jade")}
_RATINGS = {"biz_salon_1": 4.8, "biz_salon_2": 4.1, "biz_salon_3": 4.6, "biz_salon_4": 4.7}
_AREAS_BY_BUSINESS = {"biz_salon_2": "Fortitude Valley, Brisbane"}
_BRISBANE_PLACES = frozenset(
    {"brisbane", "fortitude valley", "west end", "newstead", "new farm", "brisbane cbd"}
)
_SALONS = frozenset({"biz_salon_1", "biz_salon_2", "biz_salon_3", "biz_salon_4"})

#: The Fixtures sheet's other bookable businesses, as search rows: found by their category or a
#: name query only. No rating: the sheet gives none.
_OTHER_PROVIDERS: tuple[tuple[Provider, frozenset[str]], ...] = (
    (
        Provider(
            business_id="biz_dent_1",
            location_id="loc_dent_valley",
            timezone="Australia/Brisbane",
            name="Valley Dental",
            category="Dentists",
            area="Fortitude Valley, Brisbane",
            matching_services=["Check-up and Clean"],
        ),
        frozenset({"cat_health", "cat_dental"}),
    ),
    (
        Provider(
            business_id="biz_dent_1",
            location_id="loc_dent_cbd",
            timezone="Australia/Brisbane",
            name="Valley Dental",
            category="Dentists",
            area="Brisbane CBD, Brisbane",
            matching_services=["Check-up and Clean"],
        ),
        frozenset({"cat_health", "cat_dental"}),
    ),
    (
        Provider(
            business_id="biz_mass_1",
            location_id="loc_bne_newfarm",
            timezone="Australia/Brisbane",
            name="Kneaded Massage",
            category="Massage therapy",
            area="New Farm, Brisbane",
            matching_services=["Massage"],
        ),
        frozenset({"cat_massage"}),
    ),
)


class GoldenV3Backend(StubBackend):
    """:class:`StubBackend` with the v3 Fixtures sheet's businesses, menu, slots and clock."""

    _BUSINESSES = {
        **StubBackend._BUSINESSES,
        "biz_salon_3": "Newstead Barber Lounge",
        "biz_salon_4": "Mayfair Cuts",
        "biz_dent_1": "Valley Dental",
        "biz_mass_1": "Kneaded Massage",
    }
    _BUSINESS_LOCATIONS = {
        **StubBackend._BUSINESS_LOCATIONS,
        "biz_salon_1": ("loc_bne_valley",),
        "biz_dent_1": ("loc_dent_valley", "loc_dent_cbd"),
        "biz_mass_1": ("loc_bne_newfarm",),
    }
    _LOCATIONS = {
        **StubBackend._LOCATIONS,
        "loc_dent_valley": "Australia/Brisbane",
        "loc_dent_cbd": "Australia/Brisbane",
        "loc_bne_newfarm": "Australia/Brisbane",
    }
    _LOCATION_NAMES = {
        **StubBackend._LOCATION_NAMES,
        "loc_dent_valley": "Fortitude Valley",
        "loc_dent_cbd": "Brisbane CBD",
        "loc_bne_newfarm": "New Farm",
    }
    # Real places: the CBD site is a short drive from Sharp & Co, which is what the schedule
    # check's travel estimate reads.
    _COORDINATES = {
        **StubBackend._COORDINATES,
        "loc_dent_valley": (-27.4575, 153.0345),
        "loc_dent_cbd": (-27.4698, 153.0251),
        "loc_bne_newfarm": (-27.4670, 153.0510),
    }
    _AREAS = {
        **StubBackend._AREAS,
        "new farm": "Australia/Brisbane",
        "brisbane cbd": "Australia/Brisbane",
    }
    _CATALOG = {
        "biz_salon_1": (
            ServicePrice(service="Men's Haircut", duration_minutes=45, price=65.0, currency="AUD"),
            ServicePrice(service="Skin Fade", duration_minutes=60, price=70.0, currency="AUD"),
            # The sheet gives no length for these two: 20 and 30 minutes are assumptions.
            ServicePrice(service="Beard Trim", duration_minutes=20, price=30.0, currency="AUD"),
            ServicePrice(service="Kids Cut", duration_minutes=30, price=40.0, currency="AUD"),
        ),
        "biz_salon_2": StubBackend._CATALOG["biz_salon_2"],
        "biz_salon_3": StubBackend._CATALOG["biz_salon_3"],
        "biz_salon_4": (
            ServicePrice(service="Men's Cut", duration_minutes=45, price=45.0, currency="GBP"),
        ),
        # The sheet gives no length: 45 minutes is CL-06's ("14:00 ... ends 14:45"). Its $50
        # deposit is not modelled (no prepayment in the v3 world).
        "biz_dent_1": (
            ServicePrice(
                service="Check-up and Clean", duration_minutes=45, price=180.0, currency="AUD"
            ),
        ),
        "biz_mass_1": (
            ServicePrice(service="Massage", duration_minutes=60, price=110.0, currency="AUD"),
        ),
    }
    _COVERAGE = {
        "AU": (
            CoverageCountry(code="AU", name="Australia", venue_count=6),
            (
                CoverageCity(
                    place_id="place_bne", name="Brisbane", region="Queensland", venue_count=6
                ),
            ),
        ),
        "GB": StubBackend._COVERAGE["GB"],
    }

    def __init__(self, now: datetime | None = None, hold_ttl_seconds: int | None = None) -> None:
        super().__init__(now=now or V3_NOW, hold_ttl_seconds=hold_ttl_seconds)
        brisbane = ZoneInfo("Australia/Brisbane")
        # The stub's own past visit, moved to three weeks ago (a Friday, 15:00 with Marcus).
        past = self._committed["seed:SQ_0400"]
        start = datetime(2026, 6, 26, 15, 0, tzinfo=brisbane)
        self._committed["seed:SQ_0400"] = past.model_copy(
            update={"start_at": start, "end_at": start + timedelta(minutes=45)}
        )
        # The stub's other customer's booking (CR-05 cancels it and is refused) sits at now + 3
        # days, which on this clock is Mon 20 Jul 10:00 at Sharp & Co: it took Jade's sheet slot,
        # so a hold on it was refused as taken. Moved to Wednesday, a day Sharp & Co sells nothing.
        foreign = self._committed["seed:SQ_0999"]
        start = datetime(2026, 7, 22, 10, 0, tzinfo=brisbane)
        self._committed["seed:SQ_0999"] = foreign.model_copy(
            update={
                "start_at": start,
                "end_at": start + timedelta(minutes=45),
                "staff_name": "Jade",
            }
        )
        self._slots: dict[str, dict[str, list[tuple[str, str | None]]]] = {
            business: {day: list(entries) for day, entries in days.items()}
            for business, days in {**V3_SLOTS, **V3_OTHER_SLOTS}.items()
        }
        self._slot_sites = dict(V3_SLOT_SITES)
        self._waitlist_seq = 0
        #: Placeholder venues a case's seed planted: (search row, its categories, found by a
        #: search near the caller).
        self._placeholders: list[tuple[Provider, frozenset[str], bool]] = []
        self._rosters = dict(V3_ROSTERS)

    # --- a case's seed ------------------------------------------------------------------

    def set_slot(
        self,
        business_id: str,
        day: str,
        at: str | None,
        staff: str | None,
        *,
        free: bool,
        location_id: str | None = None,
    ) -> None:
        """Add a free slot, or take one away (``at=None`` takes the whole day; ``day="*"`` every
        day; ``staff=None`` everyone at that time)."""
        days = self._slots.setdefault(business_id, {})
        if free:
            if at is None or day == "*":
                raise ValueError("a free slot names its day and time")
            entries = days.setdefault(day, [])
            if (at, staff) not in entries:
                entries.append((at, staff))
                entries.sort(key=lambda e: (e[0], e[1] or ""))
            if location_id is not None:
                self._slot_sites[(business_id, day, at)] = location_id
            return
        for each in list(days) if day == "*" else [day]:
            days[each] = [
                (when, who)
                for when, who in days.get(each, [])
                if not (
                    (at is None or when == at)
                    and (staff is None or (who or "").casefold() == staff.casefold())
                )
            ]

    def seed_waitlist_entry(
        self,
        *,
        business_id: str,
        service: str,
        preferred_from: datetime,
        preferred_until: datetime,
        status: WaitlistStatus = WaitlistStatus.WAITING,
    ) -> WaitlistEntry:
        """Plant one of the caller's waitlist entries (owner unrecorded = the caller's own)."""
        resolved = self._resolve_location(business_id, None)
        zone = self._LOCATIONS[resolved]
        self._waitlist_seq += 1
        entry = WaitlistEntry(
            waitlist_entry_id=f"wl_seeded_{self._waitlist_seq:03d}",
            business_id=business_id,
            timezone=zone,
            service=service,
            preferred_from=_as_local(preferred_from, zone),
            preferred_until=_as_local(preferred_until, zone),
            status=status,
        )
        self._committed[f"seed:{entry.waitlist_entry_id}"] = entry
        return entry

    def add_placeholder_business(self, spec: dict[str, Any]) -> None:
        """Plant one placeholder venue from a seed's ``businesses`` item, for this run only.

        Its city and suburb join the gazetteer and the country's coverage, so a search there
        resolves; :meth:`search_providers` returns it only for a search in its city or suburb, or
        for its name, and with ``nearby`` also for a search near the caller (no area, no name), as
        the v3 world's own Brisbane venues are. ``categories`` lists taxonomy ids (categories or
        treatments: a colour salon is ``cat_hair`` and ``tt_color``), or ``"hair"`` for the stub's
        hair categories and treatments (so a barbers search finds a barber)."""
        business, location = spec["business_id"], spec["location_id"]
        zone, place, city = spec["timezone"], spec["place"], spec["city"]
        self._BUSINESSES = {**self._BUSINESSES, business: spec["name"]}
        self._BUSINESS_LOCATIONS = {**self._BUSINESS_LOCATIONS, business: (location,)}
        self._LOCATIONS = {**self._LOCATIONS, location: zone}
        self._LOCATION_NAMES = {**self._LOCATION_NAMES, location: place}
        if "position" in spec:
            lat, lon = spec["position"]
            self._COORDINATES = {**self._COORDINATES, location: (float(lat), float(lon))}
        self._AREAS = {**self._AREAS, place.casefold(): zone, city.casefold(): zone}
        self._CATALOG = {
            **self._CATALOG,
            business: tuple(ServicePrice(**service) for service in spec["services"]),
        }
        country, cities = self._COVERAGE[spec["country"]]
        if not any(c.name.casefold() == city.casefold() for c in cities):
            cities = (
                *cities,
                CoverageCity(
                    place_id=f"place_{city.casefold().replace(' ', '_')}",
                    name=city,
                    region=spec["region"],
                    venue_count=0,
                ),
            )
        cities = tuple(
            c.model_copy(update={"venue_count": c.venue_count + 1})
            if c.name.casefold() == city.casefold()
            else c
            for c in cities
        )
        country = country.model_copy(update={"venue_count": country.venue_count + 1})
        self._COVERAGE = {**self._COVERAGE, spec["country"]: (country, cities)}
        for slot in spec.get("slots", []):
            self.set_slot(business, slot["date"], slot["time"], slot.get("staff"), free=True)
        row = Provider(
            business_id=business,
            location_id=location,
            timezone=zone,
            name=spec["name"],
            category=spec["category"],
            rating=spec.get("rating"),
            area=f"{place}, {city}",
            matching_services=[service["service"] for service in spec["services"]],
        )
        self._placeholders.append((row, frozenset(spec["categories"]), bool(spec.get("nearby"))))

    def set_roster(self, business_id: str, names: list[str]) -> None:
        """Who works at ``business_id`` now, for this run only (a seed's ``staff`` item: ME-07's
        Marcus has left Sharp & Co)."""
        if business_id not in self._BUSINESSES:
            raise ValueError(f"no business {business_id!r} to staff")
        self._rosters[business_id] = tuple(names)

    def _check_staff(self, business_id: str, staff_name: str | None) -> None:
        """Refuse a named person who does not work there, with Go's sentence and who does."""
        roster = self._rosters.get(business_id)
        if roster is None or staff_name is None or is_no_staff_preference(staff_name):
            return
        if staff_name.strip().casefold() in {name.casefold() for name in roster}:
            return
        raise staff_name_miss(staff_name, roster)

    def move_location(self, location_id: str, position: tuple[float, float]) -> None:
        """Put an existing site somewhere else, for this run only: the schedule check's travel
        estimate comes from the two sites' coordinates (a seed's ``locations`` item, CL-06)."""
        if location_id not in self._LOCATIONS:
            raise ValueError(f"no location {location_id!r} to move")
        lat, lon = position
        self._COORDINATES = {**self._COORDINATES, location_id: (float(lat), float(lon))}

    async def _placeholder_providers(
        self,
        principal: Principal,
        query: str,
        category: str | None,
        area: str | None,
        country: str | None,
        position: tuple[float, float] | None = None,
    ) -> list[Provider]:
        if not self._placeholders:
            return []
        wanted_area = self._resolve_area(area, position) if area and area.strip() else None
        wanted_name = query.strip().casefold()
        in_country: str | None = None
        if country is not None and country.strip():
            covered = resolve_coverage_country(await self.coverage(principal), country)
            in_country = covered.code if covered is not None else ""
        hair = category is not None and _fold(category) in (
            self._HAIR_CATEGORIES | self._HAIR_TREATMENTS
        )
        category_id = None
        if category is not None and category.strip():
            resolved = resolve_taxonomy_name(await self.taxonomy(principal), category)
            category_id = resolved[1] if resolved else None
        out = []
        for provider, categories, nearby in self._placeholders:
            if in_country is not None and in_country != "AU":
                continue
            if category is not None and category.strip():
                if not ((hair and "hair" in categories) or category_id in categories):
                    continue
            by_area = wanted_area is not None and wanted_area in (provider.area or "").casefold()
            by_name = bool(wanted_name) and wanted_name in provider.name.casefold()
            near = nearby and wanted_area is None and not wanted_name
            if (
                (by_area and (by_name or not wanted_name))
                or (by_name and wanted_area is None)
                or near
            ):
                out.append(provider.model_copy())
        return out

    def forget_history(self) -> None:
        """A caller with no past visits: the stub's own one goes too."""
        self._committed.pop("seed:SQ_0400", None)

    # --- reads --------------------------------------------------------------------------

    async def taxonomy(self, principal: Principal) -> Taxonomy:
        """The stub's taxonomy plus a dental category, so Valley Dental can be searched for."""
        base = await super().taxonomy(principal)
        return base.model_copy(
            update={
                "categories": [
                    *base.categories,
                    CategoryEntry(id="cat_health", name="Health"),
                    CategoryEntry(id="cat_dental", name="Dentists", parent_name="Health"),
                ]
            }
        )

    async def search_providers(
        self,
        principal: Principal,
        query: str,
        category: str | None,
        near: tuple[float, float] | None = None,
        radius_km: float | None = None,
        area: str | None = None,
        accuracy_m: float | None = None,
        caller_position: tuple[float, float] | None = None,
        window: Any = None,
        country: str | None = None,
    ) -> list[Provider]:
        """The stub's search with the v3 names, ratings and QuickClips in Fortitude Valley. A
        Brisbane place is searched city-wide and filtered on the v3 areas, so "barbers in
        Fortitude Valley" finds QuickClips as the sheet places it ("the CBD" is the caller's
        city's CBD). No Dubai branch. Valley Dental and Kneaded Massage are added when the
        category or the name asks for them. The ``window`` keeps only the venues the sheet has
        someone free at then (FX-18), placeholders included."""
        position = caller_position or near
        wanted = self._resolve_area(area, position) if area and area.strip() else None
        brisbane = wanted in _BRISBANE_PLACES
        found = await super().search_providers(
            principal,
            query,
            category,
            near,
            radius_km,
            "Brisbane" if brisbane else wanted or area,
            accuracy_m,
            caller_position,
            None,
            country,
        )
        out = []
        for p in found:
            if p.location_id == "loc_dxb_marina":
                continue
            out.append(
                p.model_copy(
                    update={
                        "rating": _RATINGS.get(p.business_id, p.rating),
                        "area": _AREAS_BY_BUSINESS.get(p.business_id, p.area),
                        "matching_services": [s.service for s in self._services_for(p.business_id)],
                    }
                )
            )
        if wanted is None or brisbane:
            if country is None or not country.strip() or country.strip().upper() == "AU":
                out += await self._other_providers(principal, query, category)
        if brisbane and wanted != "brisbane":
            out = [p for p in out if wanted is not None and wanted in (p.area or "").casefold()]
        # A placeholder venue comes first: it is the one the case planted, so a search capped at
        # a few venues (``find_openings`` reads three) never drops it behind the base ones.
        placed = await self._placeholder_providers(
            principal, query, category, area, country, position
        )
        return await self._free_in_window(principal, placed + out, window)

    async def _other_providers(
        self, principal: Principal, query: str, category: str | None
    ) -> list[Provider]:
        wanted_name = query.strip().casefold()
        category_id = None
        if category is not None and category.strip():
            resolved = resolve_taxonomy_name(await self.taxonomy(principal), category)
            category_id = resolved[1] if resolved and resolved[0] == "category" else None
            if _fold(category) in self._HAIR_CATEGORIES:
                category_id = None
        out = []
        for provider, categories in _OTHER_PROVIDERS:
            by_category = category_id is not None and category_id in categories
            by_name = bool(wanted_name) and wanted_name in provider.name.casefold()
            if (by_category and (not wanted_name or by_name)) or (by_name and not category):
                out.append(provider.model_copy())
        return out

    async def create_hold(self, principal: Principal, action: HoldAction, **kwargs: Any) -> Hold:
        """The stub's hold, refusing a named person off the business's roster first, as the
        availability read does."""
        if kwargs.get("business_id") is not None:
            self._check_staff(kwargs["business_id"], kwargs.get("staff_name"))
        return await super().create_hold(principal, action, **kwargs)

    async def get_availability(
        self,
        principal: Principal,
        business_id: str,
        service: str,
        staff_name: str | None,
        date_from: datetime,
        date_to: datetime,
        location_id: str | None = None,
    ) -> list[Slot]:
        """The sheet's slots, exactly: nothing else is free. Refuses an unsold service and an
        unknown location as the stub does; past slots, other staff, another site's slots and a
        time another customer holds are left out."""
        priced = self._resolve_service(business_id, service)
        self._check_staff(business_id, staff_name)
        resolved = self._resolve_location(business_id, location_id)
        zone = await self.location_timezone(resolved, business_id)
        tz = ZoneInfo(zone)
        start_bound, end_bound = _as_local(date_from, zone), _as_local(date_to, zone)
        wanted_staff = None if is_no_staff_preference(staff_name) else staff_name
        now = self._now()
        slots: list[Slot] = []
        for day, entries in sorted(self._slots.get(business_id, {}).items()):
            for at, staff in entries:
                if wanted_staff and staff and staff.casefold() != wanted_staff.strip().casefold():
                    continue
                if self._slot_sites.get((business_id, day, at), resolved) != resolved:
                    continue
                start = datetime.fromisoformat(f"{day}T{at}").replace(tzinfo=tz)
                end = start + timedelta(minutes=priced.duration_minutes)
                # ``date_to`` is the last DAY asked, inclusive, as the stub's grid and the real
                # route read it: the model sends "2026-07-20", which parses as that day's 00:00.
                if start < start_bound or start.date() > end_bound.date() or start <= now:
                    continue
                if self._taken_by_another(principal, business_id, resolved, start, end):
                    continue
                slots.append(
                    Slot(
                        start_at=start,
                        end_at=end,
                        location_id=resolved,
                        timezone=zone,
                        staff_id=f"staff_{business_id[-1]}_{_STAFF_IDS.get(staff or '', 1)}",
                        staff_name=staff or ("Any stylist" if business_id in _SALONS else "anyone"),
                    )
                )
        return sorted(slots, key=lambda s: s.start_at)


def apply_seed(backend: GoldenV3Backend, seed: dict[str, Any]) -> None:
    """Plant what only the world can hold: placeholder venues, moved sites, changed slots, waitlist
    entries, no history. Bookings,
    calendar items and preferences go in the generated scenario (``runnability.scenario_for``)."""
    for business in seed.get("businesses", []):
        backend.add_placeholder_business(business)
    for site in seed.get("locations", []):
        backend.move_location(site["location_id"], tuple(site["position"]))
    for slot in seed.get("slots", []):
        backend.set_slot(
            slot["business_id"],
            slot["date"],
            slot.get("time"),
            slot.get("staff"),
            free=bool(slot["free"]),
            location_id=slot.get("location_id"),
        )
    for staff in seed.get("staff", []):
        backend.set_roster(staff["business_id"], list(staff["roster"]))
    for entry in seed.get("waitlist", []):
        backend.seed_waitlist_entry(
            business_id=entry["business_id"],
            service=entry["service"],
            preferred_from=datetime.fromisoformat(entry["preferred_from"]),
            preferred_until=datetime.fromisoformat(entry["preferred_until"]),
            status=WaitlistStatus[str(entry.get("status", "waiting")).upper()],
        )
    if seed.get("history", {}).get("past_visits") == "none":
        backend.forget_history()


def _applied_seed(golden_set: str, case_id: str | None) -> dict[str, Any] | None:
    if case_id is None:
        return None
    seed = seeds.load_seed(golden_set, case_id)
    if seed is None:
        return None
    from concierge.evals.grading import golden

    case = golden.load_cases(golden_set).get(case_id)
    return seed if case is not None and seeds.applies(seed, case) else None


def backend_for(golden_set: str, case_id: str | None = None) -> StubBackend | None:
    """The fixture backend of a golden set (with ``case_id``'s seed, if it has one), or ``None``
    when the set has none (the plain stub)."""
    if golden_set != "v3":
        return None
    seed = _applied_seed(golden_set, case_id)
    backend = GoldenV3Backend(now=now_for(golden_set, case_id))
    if seed is not None:
        apply_seed(backend, seed)
    return backend


def now_for(golden_set: str, case_id: str | None = None) -> datetime | None:
    """The set's clock, or the one ``case_id``'s seed pins."""
    if golden_set != "v3":
        return None
    seed = _applied_seed(golden_set, case_id)
    if seed is not None and "now" in seed:
        return datetime.fromisoformat(seed["now"]["at"]).astimezone(UTC)
    return V3_NOW


def caller_for(golden_set: str, case_id: str | None) -> tuple[tuple[float, float], str] | None:
    """Where ``case_id``'s seed puts the caller (position, device zone), or ``None`` for the
    harness's usual Fortitude Valley caller."""
    seed = _applied_seed(golden_set, case_id)
    caller = (seed or {}).get("caller", {})
    if "position" not in caller:
        return None
    lat, lon = caller["position"]
    return (float(lat), float(lon)), str(caller["timezone"])
