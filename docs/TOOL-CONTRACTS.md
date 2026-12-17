# Concierge Tool Contracts

> The capability/tool surface the LangGraph brain calls. Contracts are modeled on the backend's
> designed data model (`squoot_be/schema.dbml`) so that when the real endpoints land (ROADMAP
> Phases 7–13) we swap the **stub implementation** for a real HTTP/MCP call **without changing the
> tool signature or the brain.** See [`ARCHITECTURE.md §4`](./ARCHITECTURE.md#4-the-backend-gap-and-how-we-handle-it-stubs).
>
> **Decisions:** the boundary ([ADR-0007](./adr/0007-tool-boundary-rest-now-mcp-later.md)) and the
> tiered permission model + two-phase writes ([ADR-0008](./adr/0008-permission-model-and-write-safety.md)).
> The **tiers & two-phase contract below (§Target) are already the shipped shape**, not a future
> target: `hold_create_booking`/`hold_reschedule_booking`/`hold_cancel_booking`/`hold_join_waitlist`
> propose a hold, and only `confirm_hold` — reachable exclusively through the graph's confirm-gated
> `interrupt` (ADR-0008), never a model-visible tool — commits. *(Corrected 2026-09-14,
> `concierge-real-backend-access`: this doc previously claimed a single-phase `create_booking`
> stub; the code has been two-phase since before this feature.)*

## The capability/tool split (the security seam)

- **Capability function** = the real logic. Signature: `capability(principal, <domain args>)`. It
  enforces RBAC + per-user/per-business data scoping **server-side**, keyed on the *verified*
  `principal`. Today it calls a stub; tomorrow a real backend call.
- **Tool** = a thin wrapper the LLM sees. It reads the `principal` from `RunnableConfig`
  (**out-of-band, never an LLM argument**) and calls the capability. The LLM only supplies *intent*
  args (service, date window, staff preference) — never identity.

This means a tricked model **cannot** escalate scope: identity and permissions live entirely in the
capability layer, not in anything the model controls.

---

## Tool catalog

Backing tables reference `squoot_be/schema.dbml`. `status` values are `smallint` enums per the
backend convention (`type X int` from `iota+1`). All booking side-effecting tools require a prior
`user_confirmed` (D1.8 always-confirm). Writes to the caller's own calendar items are the one
exemption: saved without confirm and reported back (ADR-0008 addendum 2026-11-06, Constitution P5).

### Read-only (some partially callable today)

**Corrected 2026-09-14 (`concierge-real-backend-access`):** this table previously named two tools
that do not exist in code at all (`get_business_info`, `leave_waitlist` — dropped below) and marked
every read as a stub. When `use_stub_tools=false`, `HttpBackend` (`tools/backend_http.py`) answers
these against real routes. `get_availability` is real too: the booking funnel's three public reads
(profile, service-staff, staff availability) were there all along (see the mapping table below).
*(Corrected 2026-10: this paragraph and the `get_availability` row used to say availability "stays
stubbed"; it has been real since the funnel reads were wired.)*

| Tool | Intent args (LLM) | Returns | Endpoint (`HttpBackend`, unstubbed) | Today |
|---|---|---|---|---|
| `list_categories` | — | `{business_types: [name…], treatments: [name…]}` — **names only**; the ids the search filters on never leave the process | `GET /v1/categories` + `GET /v1/treatment-types` (the caller's bearer), cached per process for `taxonomy_cache_ttl_seconds` (default 3600) | **real** |
| `show_last_options` | — | prose for the model ("shown again on the caller's screen: the N places from the last search (…)" / "the times from the last availability check" / "no earlier options"); the artifact (never seen by the model) names the result's `tool_call_id`, and `/v1/chat` draws that result's VenueList or SlotPicker cards again under fresh surface ids | **none** — the newest `search_providers`/`get_availability` result that offered something, read from the thread's own history (`tools/last_options.py`), which `gate` hands it out-of-band | **real** (2026-11-28, dev call d3a55502) |
| `list_areas` | `country?` (a name or ISO code off its own list) | no `country` → `{countries: [{country, code, venues}…]}`; with one → `{country, cities: [{city, region, venues}…]}` — **names only**, city place ids never leave the process; `region` is null for a city the backend gives no `admin1_name`. A country not on the list → a recovery naming the covered ones (the model maps "UK" onto "United Kingdom (GB)" itself — there is no alias table on this side) | `GET /v1/search/coverage` (countries) and `GET /v1/search/coverage?country=<code>` (cities; always an uppercase code off the list, never blank — the route reads blank as no country), the caller's bearer, each cached per process per key for `coverage_cache_ttl_seconds` (default 600); a failed read is never cached. The cities read's 422 (`country must be a supported country`) is the not-covered recovery, never an outage, and drops the cached country list | **real** (backend route in progress) |
| `search_providers` | **WHERE** `area` (a named place), with `country` when the caller named one (its ISO 3166-1 alpha-2 code, passed straight away — the search checks it against coverage, so no `list_areas` round comes first), or the caller's position (live, else last-known); **WHAT** `category` (a name from `list_categories`); **WHO** `query` (a business NAME only, when the caller named one); stated `radius_km`; **WHEN** `date` (one day) or `date_from`/`date_to` (a few days left open — "next week" — inclusive, at most 7), with `from_time`/`to_time` (24h HH:MM, both or neither, the same hours each day, venue-local); no day said = no date | `{searched, providers}` — the server's total, radius and resolved place, then the providers (each with `category`, `rating`, `area`, and `matching_services` — service NAMES, ≤3; over a range also `first_free_day`, the earliest day in it someone is free there) | `GET /v1/search/businesses` (`category_id` for a business category — a parent rolls up its children — else `treatment_type_id`; `q` for a name; ONE origin: `place_id` resolved by `GET /v1/search/suggest` (scoped to the country the caller's live or last-known position lies in — a traveller's phone in Dubai, not their Brisbane profile — else the profile's country, else unscoped, when options from several countries are listed as "Name, State, Country"; a country named in the area scopes it only when coverage lists it, so `region` is never a non-ISO word like "UK"; an exact label wins; several with the exact name — Newstead in Queensland and in Tasmania — are settled by the state the caller's live or last-known position lies in, read off a one-row point search, and the say-back names that state; with no exact place at home, a covered city with exactly that name in another country is used — "London" from Brisbane is London, England, not Londonderry — and several are refused as "Name, Region, CODE"; then a lone prefix match is used; otherwise the options are refused as "Name, State" so the caller is asked which — nothing is searched — and an area given back as "Name, State" resolves that name in that state), falling back to `place=` when suggest has no place, or `lat`/`lng`; `radius_km`; `page_size=100`; `date` + `from_time`/`to_time` for WHEN). The route takes ONE day, so a range is one search per day — the same params each day, at most 4 at once (`_RANGE_SEARCH_CONCURRENCY`) — merged in day order, each business once at its earliest free day, so venues come soonest-free first; one day failing fails the whole search rather than reading as "nobody free" that day. A WHEN window is refused before anything is sent when it is malformed, a range and a `date` together, half a range, inverted, over 7 days, beyond the 60-day horizon, or past — and a past day's refusal names today ("today is Monday 12 October 2026") in the caller's zone (profile, then the asserted one, else UTC, said so). With `country`: an uncovered country is refused naming the covered ones and nothing is sent; a covered city by that name goes straight to its coverage `place_id` with no suggest call; anything else is suggested with `region=<code>` only — never the caller's country, never the worldwide `place=` fallback; `country` with no `area` is refused ("which city?"). Rows are de-duplicated by business, then enriched with `GET /v1/marketplace/businesses/{id}/profile` for `location_id`/timezone — concurrently, in batches, until `_SEARCH_ENRICH_LIMIT` (5) succeed or `_SEARCH_ENRICH_ATTEMPTS` (10) are tried; a 404 profile is skipped. An EMPTY search by a treatment says no venue *lists* that treatment (services are often untagged) and points the model at the business type instead; an EMPTY search by a name of two or more words says names match letter for letter as a substring (`ILIKE`, so "Sharp & Co" misses "Sharp and Co.") and points the model at the name's most distinctive word | **real** |
| `get_service_pricing` | business_id | services + prices + durations + `price_type` (`fixed` → "$X", `from` → "from $X", `free` → "free") | `GET /v1/marketplace/businesses/{id}/profile`; a 404 means the business "isn't taking online bookings right now" (not a retryable error) | **real** |
| `get_opening_hours` | business_id, location_id?, `date_from`?/`date_to`? (YYYY-MM-DD, inclusive, ≤62 days; omit `date_to` for one day) | `status` (`known` \| `not_listed` \| `unavailable`), venue `timezone`, `weekly` (Monday–Sunday open/close `HH:MM` windows or `"closed"`), `closed_weekdays`, `closures` (whole-day holiday closures, annual recurrence evaluated), optional `special_hours`, and `dates` (per-date open/closed verdict when a date range was asked). Unknown is never closed (`not_listed` / `unavailable` say so plainly so the model never guesses) | `GET /v1/marketplace/businesses/{id}/profile` (`hours`, `holiday_closures`, `location.timezone`); a malformed row fails the read rather than dropping an open day; a non-primary `location_id` or missing `hours` key returns typed `status: "unavailable"` (Go gap H1 in `companions/go-squoot-be.md`) | **real** |
| `get_availability` | business_id, service, staff?, date_range, location_id?, `from_time`/`to_time`? (24h HH:MM, both or neither, venue-local; checked like the search window, refused before any read) | free slots by the venue's local day, `timezone`/`location_id` said once: each day's earliest 6 and its last, the rest counted in `not_listed` (asked for again with a narrower window); the window filters before that cap. The cap is the tool wrapper's: the backend still returns every slot | `GET …/profile` → `GET …/services/{service_id}/staff` → `GET …/staff/{staff_id}/availability` (one per eligible staff, concurrent). A service not on the menu is refused **with the menu's names**; **every** staff read failing raises (422 → outside how far ahead the business takes bookings; 429 → booking system busy) rather than answering `[]`; a naive datetime is wall-clock in the **location's** zone | **real** |
| `find_openings` | `what` (a `list_categories` name), `date`, `around` (HH:MM, ±1 h) or `from_time`/`to_time`, `near_me` or `area` (+`country`), `service`?, `any_service`? — intent only | `offer` (`one_time` / `times` / `venues` / `services` / `none`), `say` (the one line to say), `openings` (each venue with its matching services, their price and their free times **inside the window**, nearest first, at most 5) and, when none, `nearest` (the closest free time on the day and on the next). Each slot carries `start_at`, `when`, `staff_id` and `staff_name` (masked, FR-021d), passed to `hold_create_booking` as given (#283). Identifiers as handles. A missing what/when/where in the **caller's own words** is refused with the one question to ask (`tools/ask_first.py`); the caller saying "any X" forces the standard (cheapest matching) service | composes `search_providers` (with the window, then without it when empty) → `get_service_pricing` → `get_availability` for the first **3** venues and **3** matching services each (1 when delegated), all concurrent; a venue that cannot be read is skipped (`tools/openings.py`) | **real** (2026-12-01, `concierge-ask-first-booking`, #277) |
| `my_bookings` | `include_past?` (default false) | the caller's own appointments: `booking_ref`, `business_name`, `service` (line names joined with " + "), `staff_name` (first line's), times in the booking's own `timezone`, `status` by name | `GET /v1/me/appointments?from=YYYY-MM-DD` — upcoming = today in the caller's zone, `include_past` = the last 365 days ("book again"). **Nested rows** (`business{id,name}`, `services[]{name,staff{name}}`); `location_id`/`timezone` come from the row's top-level fields once the backend sends them, else from the business's profile — never defaulted | **real** |
| `my_calendar` | `date_from` (YYYY-MM-DD), `date_to?` (inclusive, default one day; at most 62 days, refused before any request) | `{timezone, items[], bookings?, not_listed?}`: each item `{title, kind, calendar?, when, where?, status?, done?}` — `kind` event, task or reminder; `when` spoken on the caller's own clock ("Tuesday the third of November, from seven in the evening until nine in the evening", "… , all day", "due … at nine in the morning"); `status` only when not confirmed, `done` only for a completed task. **No ids, no ISO times.** Booking items are counted in `bookings`, never listed — `my_bookings` is their one source, so the model says each once. At most 50 items, the rest counted in `not_listed`. Calendar consent not granted → "Not permitted …" and nothing read; a consent or window that cannot be read → "could not be read … do not say their day is clear"; a 404 window (the calendar switch off) → "no Squoot calendar to read" | **Consent first, every call:** `GET /v1/me/data-consents` (kind `calendar`, consent kind 1; never cached, as the route asks), and only when it says `granted: true`: `GET /v1/me/calendar-items?from&to&time_zone` (RFC 3339 UTC instants of the caller's local midnights, their zone) and `GET /v1/me/calendars` (names only; a failed list leaves items unnamed), at once. All on the caller's bearer. Scope `calendar:read` (ADR-0008 addendum 2026-10-31). Monorepo spec `squoot-calendar` FR-039/FR-040/INV-009 | **real** (backend routes in progress; the stub answers the same shape, consent off until `set_data_consent`) |
| `find_calendar_items` | every one optional: `kind` (event, task or reminder), `title` (the caller's words), `day` (YYYY-MM-DD), `calendar` (a calendar *name*) | `{outcome, matches[]}`: `outcome` one of `one`, `several`, `none`, `uncertain` (the window could not be read whole: never treated as no match or one match), `next_or_every` (a repeating item named with no day); each match `{title, kind, calendar, when, item_id, calendar_id, recurrence_id?, repeats}`, the three ids opaque `h_` handles issued in this conversation, never raw. A repeating item is one match; a booking is never a match | The caller's items from 30 days back to 365 days ahead, in windows of at most 62 days, every page of every window (`GET /v1/me/calendar-items?from&to&time_zone&page`), behind the same fresh consent read as `my_calendar`. Scope `calendar:read` | **planned** (T6 #239) |
| `check_schedule_conflicts` | `start_at?`, `business_id?`, `service?`, `location_id?` | a verdict, all arithmetic done here. With `start_at` (needs `business_id` + `service`): `{clash: false}`, plus `note` (the readback's own travel sentence) when a drive of two hours or less does not fit; or `{clash: true, with[], next_step}`. Without it: `{clash: false}` or `{clash: true, pairs[[a, b]], next_step}` of upcoming bookings. Each booking is `{service, business, when, ref}`: `when` spoken in its own zone with the month, and the year only when it is not the current year on that clock ("Monday the twelfth of October, from nine in the morning until half past nine in the morning, London time"), `ref` the same handle `my_bookings` gives it (omitted if the booking cannot be listed). With `start_at`, a busy event of the caller's own over the slot (Go's `clashes[]` code `calendar_event_overlap`, squoot-calendar FR-030) adds `calendar_overlaps: [Go's sentence naming it, once each]` — a warning, never a clash: the verdict stays `clash: false` and the `next_step` says to still offer the booking; it never carries a `ref`, an item id or an occurrence. Said only while the caller's calendar consent is granted (`GET /v1/me/data-consents`, read only when Go reports such an overlap; withdrawn, never given or unreadable → nothing of the event, INV-009). No ISO times, zone ids, minute counts or identifiers | `POST /me/appointments/schedule-check` (timed), plus `GET /v1/me/appointments` to name a clash; `GET /v1/me/appointments` (scan). Scope `bookings:read`. Go's response is unchanged (the iOS app reads its full shape); the verdict is this service's reduction of it | **real** (`HttpBackend.check_schedule`; the stub answers the same shape) |
| `current_date` | location_id?, area? | today's date/weekday, resolved against the stated zone (or UTC, stated explicitly, if neither is given) | server clock; no backing table | **live** |

### Side-effecting (always-confirm, two-phase)

**Corrected 2026-10 (`concierge-real-booking-writes`):** writes are real two-phase holds on the Go
front door (`booking-hold-commit`): propose a hold, read it back to the caller, wait for an explicit
yes, then commit with an idempotent `confirm_hold`; a declined or abandoned proposal is released.
The implemented tool names are `hold_create_booking` / `hold_reschedule_booking` /
`hold_cancel_booking` / `hold_join_waitlist` and the commit is `confirm_hold` (never a
model-visible tool); there is no `leave_waitlist` tool. Before a create or reschedule is proposed
the tool runs the structural schedule check (`check_schedule_conflicts`' backend). A busy event
of the caller's that this same check reports over the slot (`calendar_event_overlap`) leads the
readback in Go's own sentence, only while the calendar consent is granted; it never refuses the
proposal, and a yes still books (squoot-calendar FR-030). A refusal is
mapped to a fixed sentence; a commit with no usable answer is retried once with the same key, then
reported as "outcome unknown", never as a claim either way. `read_only_mode` stays on in every
deployed environment until Go's hold routes are deployed there, and refuses every write first.
Without `use_stub_tools`, the stub's in-memory holds are replaced by these routes.

| Tool | Intent args (LLM) | Returns | Backing | Today |
|---|---|---|---|---|
| `hold_create_booking` | business_id, service, start_at, location_id?, staff_id?, staff_name? (neither = no preference; `staff_id` wins) | `booking_ref`, status | `POST /v1/me/booking-holds` (action `create`) then `…/{id}/confirm` | **real** (stub when `use_stub_tools`) |
| `hold_reschedule_booking` | booking_ref, new_start_at | new booking + `rescheduled_from_ref` link | hold action `reschedule`, addressed by the booking's appointment id | **real** |
| `hold_cancel_booking` | booking_ref, reason? | cancelled status | hold action `cancel`; the backend enforces its 24h cancellation window | **real** |
| `hold_join_waitlist` | business_id, service, staff?, preferred_from/until, location_id? | waitlist entry (status=waiting) | hold action `join_waitlist`; undone by `DELETE /v1/me/waitlist/{id}` | **real** |

The live write suite (`tests/integration/test_backend_http_writes_live.py`) drives the real client
through check, propose, commit, replay, reschedule and cancel; it is opt-in via
`CONCIERGE_TEST_WRITES=1` and reports whether it ran (TC-096, TC-099).

#### Schedule clashes: a card, and spoken once per call *(owner decision 2026-12-12, golden CL-05)*

A clash a create or reschedule proposal meets is shown to the caller as a **clash card** and
**spoken once per call**. The clashes are: a busy event in the caller's calendar over the slot
(`calendar_event`, warns), a drive too tight to the booking next to the slot (`travel_gap`,
warns), and one of the caller's own bookings over the slot (`booking`, refused in code before any
hold, FR-032). Each is built in code from the schedule check the proposal already ran
(`tools/conflicts.py`: `event_note`, `travel_note`, `booking_note`; `Hold.clashes`,
`contracts.ClashNote`), never from the model's words, and carries no id (INV-003).

- **Spoken.** A warning clash leads the readback in one compact sentence, the event and its start
  in words: `Overlaps "Team standup" at three.` (A full spoken range took the CL-05 and CL-08
  readbacks over the 30 words a readback may run, golden Q01; the card carries the end.) On the
  HTTP path Go's sentence (`eventOverlapMessage`, `This time overlaps your event "Team standup",
  15:00–15:15.`) is parsed, where the readback is assembled, for the title and the two clocks and
  said again this way; an all-day event is `Overlaps "Holiday", all day.`; any other Go text keeps its
  words with every 24-hour clock said in words (Go's travel sentence: "which ends at quarter to three"). The model-visible
  `check_schedule_conflicts` result still carries Go's sentence unchanged.
- **Once.** The gate (`brain/clashes.py`) leaves a clash's sentence out of a later readback when the
  call already said it: an earlier readback carried it, or, for a
  calendar event, the agent's own reply named it after a `check_schedule_conflicts` result
  reported it. A clash is the same clash by kind, title and time (`ClashNote.key`). The first
  mention stays; the yes, the hold and the commit are unchanged (always-confirm). What was said
  and shown is recorded on the hold's own tool answer (`response_metadata["clashes_told"]`, hashed
  marks of the keys, never sent to a model; `confirm` stamps it), not in graph state, whose keys
  are pinned (INV-001).
- **Card.** Sent once per clash per call: with the readback whose hold first met
  it, ahead of the ConfirmBooking card (the gate's interrupt carries it as `clash_cards`, never
  sent on the `confirm` event), or, for a booking clash, with the refused proposal's tool result
  (its artifact `{"clashes": [...]}`, no `hold_id`). Only to a client that lists the catalog.

The card is one A2UI `action` (`agent_ui/cards.py::clash_card`), built from the catalog's
building blocks, since `squoot.concierge.v1` has no clash component:

```json
{"type": "a2ui", "data": {"messages": [
  {"version": "1.0", "createSurface": {"surfaceId": "clash-<16 hex of sha256(key)>",
    "catalogId": "squoot.concierge.v1", "components": [
      {"id": "root", "component": "Card", "child": "body"},
      {"id": "body", "component": "Column", "children": ["caption", "title", "when", "slot"]},
      {"id": "caption", "component": "Text", "variant": "caption", "text": "Overlaps your calendar"},
      {"id": "title", "component": "Text", "variant": "title", "text": "Team standup"},
      {"id": "when", "component": "Text", "text": "Monday 20 July, 3:00 pm – 3:15 pm"},
      {"id": "slot", "component": "Text", "variant": "caption",
       "text": "Proposed: Monday 20 July, 3:00 pm – 3:45 pm"}]}},
  {"version": "1.0", "updateDataModel": {"surfaceId": "clash-…", "path": "/", "value": {"clash": {
    "kind": "calendar_event", "title": "Team standup",
    "startAt": "2026-07-20T15:00:00+10:00", "endAt": "2026-07-20T15:15:00+10:00",
    "allDay": false, "timeZone": "Australia/Brisbane",
    "slot": {"startAt": "2026-07-20T15:00:00+10:00", "endAt": "2026-07-20T15:45:00+10:00"}}}}}
]}}
```

`kind` is `calendar_event` | `booking` | `travel_gap` (captions "Overlaps your calendar", "Overlaps
one of your bookings", "Tight to get there"); `title` is the event's title, or the booking's
"<service> at <venue>"; `startAt`/`endAt` are absent for an all-day event (`when` then reads
"<day>, all day") or an event Go did not time; `when` is absent when neither is known. The surface
id is the same for the same clash all call. The data model carries the facts for an app that draws
its own clash card; **the iOS app must render the card** (today it draws the building blocks as
they are; a native clash component would be a new catalog id). The eval adapter records it as a
`clash_card_shown` UI event (`evals/grading/adapter.py`).


### Calendar item writes (unheld, reported back)

**Added 2026-11-06 (`concierge-calendar-write`, ADR-0008 addendum `calendar:write`).** Writes to
the caller's **own** calendar items — events, tasks and reminders — are saved **without** the
hold→confirm step and always reported back (Constitution P5 exemption). They are not `hold_*`
tools and are not in `SIDE_EFFECTING_TOOLS`: the graph's `gate` runs each one inline (no
`interrupt`, no `confirm`), one at a time in the order asked, at most five per caller turn, and
answers each `tool_call_id` once with the report-back the reply is written from. Every write
reads the calendar consent afresh first (`GET /v1/me/data-consents`, kind `calendar`; not granted
→ nothing written, and the caller is told to turn calendar access on in Settings), fails closed
with no principal, is refused in read-only mode, and is refused when the token lists its scopes
without `calendar:write`. Each write touches one item within the scope the caller named — no bulk
change, no write to a calendar itself. Item and calendar ids reach the model only as opaque `h_`
handles; a write resolves them strictly (a value not issued in this conversation fails closed).
Times are the caller's local wall clock (`HH:MM`) in their own zone. Bookings never go through
these tools.

| Tool | Intent args (LLM) | Returns | Backing | Today |
|---|---|---|---|---|
| `add_calendar_item` | `kind` (event, task or reminder), `title`, `day?` (YYYY-MM-DD), `start?` / `end?` / `due?` (HH:MM, local), `calendar?` (a calendar *name*), `all_day?`, `notes?`, `location?`, `alerts?` (minutes before), `repeat?` | `{kind, title, when, calendar}` — `when` said the way `my_calendar` says it ("Tuesday the third of November, from seven in the evening until nine in the evening", "due … at nine in the morning"); no raw ids | consent, then `GET /v1/me/calendars` (the named calendar, else the default; names for the report-back), then `POST /v1/me/calendars/{id}/items` on the caller's bearer, the body carrying only stated fields. Scope `calendar:write` | **real** (T2 #235; the stub saves what `my_calendar` then lists). Defaults (FR-002..FR-010, FR-035, FR-050) **planned** T3 #236; `uid` retry, read-only wording and the write log **planned** T4 #237 |
| `change_calendar_item` | `item_id`, `calendar_id` (handles), `recurrence_id?` (handle), `scope` (`this` default, `following`, `series`), then any of `title`, `day`, `start`, `end`, `due`, `notes`, `location`, `alerts`, `repeat`, `priority`, `move_to_calendar` (a name) | the same report-back as `add_calendar_item`, plus the item's handle | `GET …/items/{item_id}` (version from `ETag`), then `PATCH /v1/me/calendars/{id}/items/{item_id}` with `If-Match`, the scope in the query (`recurrence_id`, `range=following`); a `412` is re-read and re-applied once if still the same item. Scope `calendar:write` | **planned** (T7 #240) |
| `mark_calendar_item_done` | `item_id`, `calendar_id` (handles), `recurrence_id?` (handle), `done` (default true) | `{kind, title, done}` | `PATCH …/items/{item_id}` with `progress` and `If-Match`; an event is never patched (only tasks and reminders can be done). Scope `calendar:write` | **planned** (T8 #241) |
| `remove_calendar_item` | `item_id` (one handle, never a list), `calendar_id` (handle), `recurrence_id?` (handle), `scope` (`this` default, `following`, `series`) | `{deleted: true, …}`; a retried delete that finds the item gone reports it deleted | `DELETE /v1/me/calendars/{id}/items/{item_id}` with `If-Match`, the scope in the query. Scope `calendar:write` | **planned** (T9 #242) |

The item search these writes rely on, `find_calendar_items`, is a read (scope `calendar:read`) and
is listed with the reads above.

### Stated preferences (unheld, reported back; behind a flag)

**Added 2026-12-11 (`concierge-agent-parity` Phase 1b, D12/D14).** Built into the catalog only with
`learned_preferences_enabled` (default off); each capability reads the flag again when called. The
caller's own data, stored in Go next to their account; never in a background run's catalog (their
scopes live in `PREFERENCE_TOOL_SCOPES`, apart from `TOOL_SCOPES`). Not held for a yes (D12a): the
reply says what was saved or forgotten. No id or session ever reaches the model.

| Tool | Intent args | Returns | Backend | Status |
| --- | --- | --- | --- | --- |
| `remember_preference` | `kind` (`time_of_day`, `staff`, `location`, `service`, `payment`, `note`), `value` (the caller's words, ≤ 80 chars) | `Saved (<kind words>): "<value>". Tell the caller …` or `Not saved: …` | checks first, in order: flag, kind and length, sensitive / other-person / identifier filter, the value's words must be the caller's own in this thread (handed over out of band by `gate`), previous-bookings consent read fresh (A13); then `POST /v1/me/concierge/preferences`. Scope `preferences:write` | **stub**; HTTP written against `companions/contracts.md` § 9, Go pending (T5.12) |
| `my_preferences` | — | `{preferences: [{kind, value, saved_on}]}`, newest first, or "no saved preferences" | `GET /v1/me/concierge/preferences`; no consent needed. Scope `preferences:read` | as above |
| `forget_preference` | `what?` (the caller's words), `everything?` | `Forgotten: "…"`, or `Not forgotten: …` naming the matches or what is saved | `DELETE /v1/me/concierge/preferences/{id}` (one match only) or `DELETE /v1/me/concierge/preferences`; no consent needed. Scope `preferences:write` | as above |

**No payment tool** — book-only, pay-at-venue (D1.7/D2.5).

---

## Stub behaviour (P0/P1)

Stubs return deterministic, realistic fixtures shaped like the eventual entity so the brain and
evals exercise real reasoning paths:

- `get_availability` derives free slots from a fake weekly shift grid minus a few fake bookings, so
  "not available at 2pm, next is 3pm / next day 2pm" flows work.
- `create_booking` returns a synthetic `booking_ref` (e.g. `SQ-XXXXXX`) and `status=confirmed` or
  `pending` depending on a fake `business_settings.auto_confirm_bookings`.
- `join_waitlist` returns a fake `waitlist_entry_id` with `status=waiting`.

The clash check is **structural**, not the model's reasoning: before a create or reschedule hold is
proposed, the capability runs `check_schedule` (the backend's `POST /v1/me/appointments/schedule-check`;
the stub answers the same shape from its own bookings), and a clash or a tight travel gap is put
to the caller first. A drive estimated at over two hours is never mentioned. The "you already have a 1pm that would clash" path is therefore testable
against stub data and real data alike.

---

## Target contract (P1+) — tiers, two-phase writes, safety  *(ADR-0008)*

**Three tiers define what the agent can and cannot do:**

- **Tier 0 — read, autonomous** (no gate): `list_categories`, `list_areas`, `search_providers`, `show_last_options`,
  `get_service_pricing`, `get_opening_hours`, `get_availability`, `my_bookings` (`get_business_info`/`find_available_slots` do not exist as
  separate tools — dropped, corrected 2026-09-14). Scopes `availability:read`, `bookings:read`.
  `readOnlyHint: true` when MCP arrives.
- **Tier 1 — side-effecting, always confirmed, TWO-PHASE** (scopes `bookings:write`,
  `waitlist:write`):

  | Propose (Tier-1a) | Gate | Commit (Tier-1b) |
  |---|---|---|
  | `hold_create_booking(intent…)` → `{hold_id, summary, expires_at}` (a hold validates the request and binds its details to the caller; it does not block the slot, so the commit can still be refused if the time went meanwhile; ~5-min TTL) | graph `interrupt` surfaces `summary`, awaits `user_confirmed` | `confirm_hold(hold_id, idempotency_key)` → `{booking_ref, status}` — not a model-visible tool at all (§ header above) |
  | `hold_reschedule_booking`/`hold_cancel_booking`/`hold_join_waitlist` each mirror this propose→confirm shape | | idempotency_key derived from `thread_id`+turn → replay-safe |

  The **backend contract makes an unconfirmed write impossible** (no booking without a valid hold);
  the **graph gate makes it unreachable**; expiry auto-rolls-back. See `SPECIFICATION.md §6`.
- **Calendar items — side-effecting, unconfirmed, reported back** (scope `calendar:write`,
  ADR-0008 addendum 2026-11-06): `add_calendar_item`, `change_calendar_item`,
  `mark_calendar_item_done`, `remove_calendar_item`. Bounded: one item per write, the named scope
  only, at most five per caller turn, consent read before each, refused in read-only mode. Never a
  booking.
- **Tier 2 — NOT EXPOSED**: payments, refunds, staff/business management, anything crossing
  client↔business mode. Absent from the catalog entirely — invisible, not merely forbidden.

**Per-audience visibility:** a client-mode principal binds only the consumer tool set; business-mode
binds a role-filtered set. Tools outside the audience are not shown to the model.

**Contract style** (Anthropic "writing effective tools"): coarse **task-level** tools
(`find_available_slots` does service/staff resolution + the availability join server-side) over
CRUD; **intent-only** args (identity injected out-of-band); **semantic** responses (labels, not raw
UUIDs/enum ints — translate the `IntEnum`s at the boundary); **errors written as recovery
instructions** ("hold expired; create a new hold"); **namespaced** names (`bookings_*`);
`response_format: concise|detailed`.

**Write-safety kit** (all Tier-1): mandatory `Idempotency-Key`; per-user AND per-agent rate limits +
circuit breakers; per-tool feature flags (`confirm_booking` individually killable) + a global
read-only mode (generalizes `CONCIERGE_USE_STUB_TOOLS`); audit every call with `sub`/`act`/args/
result/trace-id into Langfuse + backend logs.

**Attenuated delegation:** the concierge calls the backend with a short-lived, audience-restricted
token (`sub`=user, `act`=`squoot-concierge`, scopes = the tier subset), **never** the raw user
session token. The agent's ceiling is a **subset** of the user's own permissions.

---

## Where the caller is  *(a search hint, never authority)*

`search_providers` searches near the caller by default. Where "near" comes from, strongest first:

1. **Live** — the device's position on this turn (`X-User-Location`), with its accuracy in metres
   (`X-User-Location-Accuracy`; finite, > 0, ≤ 100 000 — anything else is ignored).
2. **Last-known** — the last valid position the caller shared, remembered per user
   (`concierge:lastloc:{user_id}` in Redis, in-process in dev; TTL `last_location_ttl_seconds`,
   default 3 days). `where_am_i` reports `"source": "device"` or `"last_known"` (with `age_hours`),
   and the search say-back says "near where the caller was last time".
3. **None** — a search with no business name — a *kind of service*, or nothing at all — is then
   refused with "ask which suburb or city" and nothing is sent; it is never run across the whole
   country. (A search by business name stays allowed, with or without a category: a named business
   is findable anywhere.)

**Why there is no precise position** — `X-User-Location-Status`, one of `off` (permission denied
or restricted, or location services disabled), `approximate` (reduced accuracy, beside the
approximate position) or `unavailable` (permission on, no fix in time); never sent with a precise
fix, and any other value is ignored. Read at both edges (text API and voice offer) and forwarded on
every voice path like the accuracy. It only words a tip, at most once per call (ledger key
`concierge:nudge:{thread}:{tip}`, Redis `SET NX` with the conversation TTL): `off` adds to the
"which suburb or city" refusal that turning on location for Squoot in Settings finds places right
near them; `unavailable` just asks; `approximate` searches as normal and may add to the say-back that
precise location gives closer results. Never beside a place the caller named.

The radius around the caller is the stated one, else `max(search_default_radius_km (5), accuracy)`;
around a named `area` it is the stated one or the place's own default. The model chooses *whether*
to search near the caller, never *where the caller is* (Constitution P4); none of it is an
authorization input. Voice carries all of it exactly as it carries the position, on both of the
realtime agent's brain paths (`ask_the_concierge`, `submit_gate_answer`), including `X-Timezone`.

---

## Timezones  *(FR-013, SC-008; see `_spec/features/concierge-timezone-correctness/specification.md`)*

**The rule:** the **business location** is the clock. The business location's IANA timezone
governs every time-bearing field below — never UTC, never a silent default. The **caller's**
location (device GPS, spoken area) is a **search hint only** and is never a clock: it may narrow
*where* `search_providers`/`get_availability` look, but it never determines what a date, weekday
or time *means*. **IANA zone identifiers** (`zoneinfo` keys, e.g. `Australia/Brisbane`) are the
interchange form throughout — the only form that survives DST correctly (A4). A **naive**
datetime (no offset, no zone) is interpreted as **wall-clock time in the governing location's own
timezone**, never as UTC. An **absent or indeterminate** timezone is an **error at the tool
contract boundary**, not something to default — `contracts.py`'s `AwareDatetime` fields reject a
naive datetime and `IanaTimezone` fields reject anything that is not a real `zoneinfo` key
(INV-001/002/003).

| Field | Governs | Governing zone |
|---|---|---|
| `Provider.timezone` | itself — the machine-readable IANA zone of `Provider.location_id` | the provider's own location (distinct from the human-readable `area` prose) |
| `OpeningHours.timezone` | every weekly `HH:MM` interval, closed weekday, holiday closure date, special-hours date, and `get_opening_hours` `date_from`/`date_to` evaluation | the venue location's own IANA zone (required for `known`/`not_listed`; optional only for `unavailable`, which carries no times) |
| `Slot.start_at` / `Slot.end_at` | the slot's wall-clock instants | `Slot.timezone` — the location (`Slot.location_id`) offering that slot |
| `Booking.start_at` / `Booking.end_at` | the booking's wall-clock instants | `Booking.timezone` — the location (`Booking.location_id`) the appointment is at |
| `Hold.start_at` | the proposed booking/reschedule instant | `Hold.timezone` — the target location's zone (create/reschedule); inherited from the existing booking's location (cancel) |
| `Hold.previous_start_at` | the existing booking's current start (reschedule/cancel holds), named in the readback | `Hold.timezone` — the booking's own location's zone |
| `Hold.free_instead` | up to two free starts the same day, nearest first, that clash with no calendar event or booking; offered when a calendar clash was not yet heard (golden round 5, FX-06) | `Hold.timezone` — the target location's zone |
| `Hold.expires_at` | the hold's own TTL instant | `Hold.timezone` (the hold always carries a governing zone, even though `expires_at` is itself typically read as a short server-side TTL) |
| `ClashNote.start_at` / `ClashNote.end_at` / `ClashNote.slot_start_at` / `ClashNote.slot_end_at` | a schedule clash's own instants (absent for an all-day event) and the proposed slot it meets, shown on the clash card | `ClashNote.timezone` — the slot's location zone, the clock the card and the spoken sentence read them on |
| `Hold.preferred_until` | the proposed waitlist window end | `Hold.timezone` — the target location's zone (join-waitlist holds only) |
| `WaitlistEntry.preferred_from` / `WaitlistEntry.preferred_until` | the entry's preferred wall-clock window | `WaitlistEntry.timezone` — the business location the entry is against |
| `get_availability.date_from` / `get_availability.date_to` | the search window | the resolved `location_id`'s zone once known; while only searching, the search `area`'s zone (a hint, not yet a clock) |
| `search_providers.date` / `search_providers.date_from` / `search_providers.date_to` (with `from_time`/`to_time`) | which days (and hours) a venue must have someone free | each venue's own local zone, as the route reads it; checked against UTC's today ± 1 day, and a past day is refused naming today in the caller's zone (a hint for the model's arithmetic, never a venue's clock) |
| `hold_create_booking.start_at`, `hold_reschedule_booking.new_start_at` | the proposed instant | the target location's IANA zone — a naive value is wall-clock time in that zone, never UTC |
| `hold_join_waitlist.preferred_from` / `preferred_until` | the proposed preferred window | the target location's IANA zone, same rule as above |
| `my_calendar.date_from` / `my_calendar.date_to` (input) and its items' `when` | which local days are read, and how each item's time is said | the **caller's own** zone (profile, then the asserted one, else UTC, which the answer's `timezone` states) — the caller's calendar is theirs, so their clock governs, never a business location's; an all-day item is a date, not an instant |
| `current_date.location_id` (input) | which zone the returned clock resolves against | the named location's own IANA zone |
| `current_date.area` (input) | which zone the returned clock resolves against, before a location is chosen | the named search area's zone — a hint used only because no location exists yet, per INV-002 |
| `current_date` (output, neither arg given) | the returned date/weekday | UTC, stated explicitly as UTC in the response — never presented as a location's wall-clock |

A time value that cannot be resolved to a specific, determinate zone must be refused rather than
guessed (FR-011): a naive `datetime` fails `AwareDatetime` validation, and a non-`zoneinfo` string
fails `IanaTimezone` validation, both before the value can reach a hold or a commit (SC-005).

---

## Swap plan (P2 → curated MCP)  *(ADR-0007)*

The boundary is **direct REST behind the `BookingBackend` seam now**, designed *as if* it were a
curated MCP catalog (versioned, per-audience, task-level). When the remaining Phases 7–13 routes
land, replace each capability's stub body with a real backend call — tool wrappers, signatures,
brain, prompts, and evals untouched.

**Tool → endpoint mapping (produced by `concierge-real-backend-access`, 2026-09-14 — verified
against `tools/backend_http.py` as it stood when this was written, not the original "when
`api/openapi.yaml` adds the booking paths" deferral, which is now moot for the reads):**

| Tool | Endpoint | Landed |
|---|---|---|
| `my_bookings` | `GET /v1/me/appointments?from=` | T-1; nested shape + history window 2026-10 |
| `get_service_pricing` | `GET /v1/marketplace/businesses/{id}/profile` | T-3a |
| `get_opening_hours` | `GET /v1/marketplace/businesses/{id}/profile` (`hours`, `holiday_closures`, `location.timezone`; primary location only until Go H1) | 2026-12-12 |
| `search_providers` | `GET /v1/search/businesses` (`category_id` / `treatment_type_id` / `q`; `place_id` via `GET /v1/search/suggest`, or straight from `GET /v1/search/coverage` for a covered city) + per-row profile enrichment | T-3b; category + area 2026-10; `country` + cities abroad 2026-10 |
| `list_categories` | `GET /v1/categories` + `GET /v1/treatment-types` | 2026-10 |
| `list_areas` | `GET /v1/search/coverage` + `GET /v1/search/coverage?country=<code>` | 2026-10 (against the contract; the Go route is landing alongside) |
| `get_availability` | `GET …/profile` + `GET …/services/{service_id}/staff` + `GET …/staff/{staff_id}/availability` | real — the routes existed (Orkateq/squoot#1132 was a seed gap, not a missing route) |
| `hold_create_booking` / `hold_reschedule_booking` / `hold_cancel_booking` / `hold_join_waitlist` (propose) | `POST /v1/me/booking-holds` (`action` = create / reschedule / cancel / join_waitlist) | `concierge-real-booking-writes` |
| `confirm_hold` (commit) | `POST /v1/me/booking-holds/{id}/confirm` + `Idempotency-Key`; a same-key replay returns the same body (`Idempotent-Replayed: true`) | `concierge-real-booking-writes` |
| release (declined / abandoned proposal) | `DELETE /v1/me/booking-holds/{id}` | `concierge-real-booking-writes` |
| `check_schedule_conflicts` (timed) | `POST /v1/me/appointments/schedule-check` | `concierge-real-booking-writes` |
| waitlist read / leave (not model tools: live-suite and eval teardown) | `GET /v1/me/waitlist`, `DELETE /v1/me/waitlist/{id}` | `concierge-real-booking-writes` |

**Promote to a real MCP server only when a trigger fires** — a 2nd consumer (externally-hosted voice
foreground, web agent, partner agents), another team consuming the catalog, or an ecosystem play.
Build shape then: stateless streamable HTTP, OAuth 2.1 resource server on the existing AS, RFC 8707
audience validation, **scope-filtered `tools/list`** (SEP-1881), honest annotations, token exchange
(never pass-through). Reject the original "expose **all** tooling, **discoverable**" framing — it
fails curation, discovery-security, and the consumer-count test.
