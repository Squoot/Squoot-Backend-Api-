"""Compact tool descriptions: what the model is bound with ``compact_tool_schemas_enabled`` on.

The tool schemas are about 60% of every turn's prompt (concierge-agent-parity T1.14,
``notes/skills-baseline.md``). With the flag on, the model is bound one entry per real tool with
the same name and the same argument schema (names, types, defaults, required-ness, enums), and the
shorter description below in place of the tool's docstring. Only descriptions change: the gate, the
handles and the capabilities never see the difference, because the graph still runs the real tool
by name (``build_graph``'s ``tools_by_name``). With the flag off, the model is bound the real tools,
exactly as before (INV-005).

Each compact text keeps the behavioural constraints that matter for safety and correctness (hold
semantics, never commit, what each argument means, what a result's fields mean) and drops
repetition, examples, and guidance the always-loaded core rules already carry
(``prompt_rules.render_skills``'s core: resolving dates with ``current_date``, calling independent
tools together, the farewell with ``end_call``). The real tools carry no per-argument descriptions
today (each argument is described in the tool's own text), so there are none to shorten; the
argument schema is copied as is.

The texts are data, in ``build_tools``'s order, so a reviewer can read each beside its tool's
docstring. A tool with no entry here fails the build of the compact catalog rather than falling
back to its long text. Tool descriptions are contract (ADR-0007): a change here needs an eval run
before the flag goes on anywhere.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any, Final

from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from concierge.config import get_settings

COMPACT_DESCRIPTIONS: Final[dict[str, str]] = {
    "current_date": (
        "Today's date and time in a stated zone. With no arguments: the caller's own zone. Once a "
        "location is chosen: its `location_id` and its `business_id` together, exactly as one "
        "search result gave them. Never pass `area`. The result names the zone and where it came "
        "from. `weekday_dates` is the date of a weekday said alone: the next one, so today's own "
        'weekday ("Friday" on a Friday) is a week from today; only "today" means today, and '
        '"this" with today\'s own weekday ("this Friday" on a Friday, `this_weekday`): check '
        'today, say its date, and ask only "Or did you mean next Friday?"'
    ),
    "where_am_i": (
        "Whether the caller's own position is known. Not needed before a search: "
        "`search_providers` already searches near the caller. `source`: `device` is where their "
        "device is now; `last_known` is the last position they shared, `age_hours` ago — say "
        '"near where you were last time", never "where you are". `{"known": false}`: ask which '
        "suburb or city; never guess or search everywhere. A position is where to look, never "
        "who they are."
    ),
    "end_call": (
        "End the call once the user has clearly finished. Call it on its own. After the tool "
        'returns {"ended": true}, give a one-line farewell as the final text reply. '
        "Never call it to escape a hard turn, or while anything is unresolved (a pending "
        "confirmation, an unanswered question or offer); if unsure, ask. Hanging up is "
        "unrecoverable."
    ),
    "show_last_options": (
        "Show again on the caller's screen the options last offered: places from the latest "
        "search, times from the latest availability check, services from the latest price list. "
        "For when they ask to see them again or cannot see them. `what`: `places`, `times` or "
        "`services`; omit for whichever came last. Searches and checks nothing new: to look again, "
        "call `search_providers`, `get_availability` or `get_service_pricing`. Never for a booking "
        "waiting for a yes."
    ),
    "search_providers": (
        "Find businesses to book: WHERE + WHAT + WHEN, and WHO only if the caller named a "
        "business.\n"
        "WHERE: `area` is a place the caller NAMED, even one they are not in (their own country "
        "first, then the cities Squoot covers elsewhere). If they named a country, pass the city "
        "alone as `area` and the country's ISO 3166-1 alpha-2 code as `country` (area=London, "
        "country=GB); do not call `list_areas` first; never put the country inside `area`. A "
        "country not covered is refused with the ones that are: search again with a listed code "
        "if they meant one, else say there are no venues there yet. Otherwise `near_caller` "
        "(default true) searches near the caller: do not ask where first; if no position is "
        "known, the result says to ask which suburb.\n"
        "WHAT: `category` is the closest NAME from `list_categories`; get them from "
        "`list_categories` if you have not (in the same turn as `current_date`); only those names "
        "work. A search for a kind of service always needs a place, never the whole country.\n"
        "WHO: `query` is a business NAME the caller said; never a place or a kind of service.\n"
        "WHEN: `date` (YYYY-MM-DD) for one day they named, or `date_from`/`date_to` (inclusive, "
        "at most 7 days) for days left open; optional `from_time`/`to_time` (24h HH:MM, both or "
        "neither, each venue's local time): morning 08:00-12:00, (around) lunch 11:00-14:00, "
        'afternoon 12:00-17:00, evening 17:00-21:00, "at four" 16:00-17:00. Set them whenever the caller said a day or time, '
        "unless they named the business (search by name alone and give the day and time to "
        "`get_availability`). No day said: no date, never pick one. Only venues with someone free "
        "then come back; over a range each gives its `first_free_day`.\n"
        "A staff name never goes into a search: pass it to `get_availability` as `staff_name` "
        "once a venue is picked. `radius_km`: only a distance the caller stated; at most 100.\n"
        "Say back the place and radius from the result's `searched` line. If it is not the place "
        "they meant, say where it looked and ask for a nearby larger place; if it used where they "
        'WERE last time, say so, not "near you". `matching_services` say why a venue fits, with '
        '`matching_service_prices` when available (say by `price_type`: `fixed` "$40", `from` '
        '"from $40", `free` "free"); without them, get prices from `find_openings` or '
        "`get_service_pricing`. Empty means nothing within THAT radius: never "
        "widen without telling them first. A place not found: ask for a nearby suburb or city, "
        "never call it empty. Several places match: ask which, then search again with `area` "
        "exactly as listed."
    ),
    "list_categories": (
        "The business types and treatments a search can use. Needed before any `category` "
        "search; call it alongside tools that do not need it, once per conversation. Pick the "
        'CLOSEST name to the caller\'s words ("skin fade" -> "Barbershops"); only these names '
        "work. Nothing close: ask what kind of place they want, never a loose match. Returns "
        "`business_types` and `treatments`."
    ),
    "list_areas": (
        "Where Squoot has bookable venues. Only when the caller asks where Squoot is available "
        "or which cities it covers; never needed before a search (`search_providers` takes "
        "`country` and says which are covered). No `country`: `countries`, each with name, ISO "
        '`code` and `venues`; match the caller\'s word yourself ("UK" -> GB). With `country` (a '
        "name or code): its `cities`, each with `region` and `venues`. A country not listed has "
        "no venues yet: say so, do not search it."
    ),
    "get_service_pricing": (
        "A business's services with duration and price. Say each price by its `price_type`: "
        '`fixed` -> "$40", `from` -> "from $40" (never as the exact price), `free` -> "free". '
        '"Isn\'t taking online bookings" is final for now: say so and offer another venue.'
    ),
    "get_opening_hours": (
        "A venue's weekly opening hours, closed days and holiday closures on its own local clock. "
        "Pass `location_id` from the search result or the caller's choice for a multi-location "
        "business. Optional `date_from`/`date_to` (YYYY-MM-DD, inclusive, at most 62 days; omit "
        "`date_to` for one day) evaluate those exact dates. Check `status`: `known` lists "
        "`weekly` windows or `closed`, `closed_weekdays`, `closures` and `dates`; call a day "
        "closed only when it says so. `not_listed` or `unavailable`: unknown is NOT closed; say "
        "you cannot see their opening hours and never guess."
    ),
    "get_availability": (
        "Free slots for a service (and optional staff) in a date range. For a multi-location "
        "business pass `location_id` from the search result for the place the caller named, or "
        "the location they chose; without it such a business refuses, so ask which location only "
        "when you have neither. `from_time`/`to_time` (24h HH:MM, both or "
        'neither, the venue\'s local time) narrow every day: "after five" = 17:00-23:59, '
        '"(around) lunch" = 11:00-14:00. Slots '
        "come by day, the earliest few and the last; `not_listed` says how many more and between "
        "which times. An unlisted time may be free: check it by asking for that day with "
        "`from_time`/`to_time` around it. Never offer a time that was not listed. Say each "
        "slot's `when` exactly, never a time worked out or rounded from `start_at`. Pass "
        "`start_at` unchanged to a `hold_*` call."
    ),
    "find_openings": (
        "Find REAL free times for a service when the caller named no business. It checks real "
        "availability at the nearest venues; only venues free for that service inside the window "
        "come back, with times and prices. Never call a venue free from anything else: a search "
        "hit only means SOMEONE there is free. It needs WHAT, WHEN (a day is enough) and WHERE "
        "from the caller's own words; if one is missing it searches nothing and gives the one "
        "question to ask: ask just that, in the language of the call.\n"
        "WHAT: `what` is the closest NAME from `list_categories`; `service` only a specific "
        "service the caller named; `any_service` true when they left the kind to you (the "
        "standard, cheapest one is picked).\n"
        "WHEN: `date` (YYYY-MM-DD) and either `around` (24h HH:MM, the rough time: around midday "
        "= 12:00) or `from_time`/`to_time` (morning 08:00-12:00, (around) lunch 11:00-14:00, "
        "afternoon 12:00-17:00, evening 17:00-21:00); neither for a day left open.\n"
        "WHERE: `near_me` true when they said near them or named no place (a shared device "
        "location is the where), or `area` for a place they named (`country`, its ISO code, "
        "only when they named a country).\n"
        "Say the result's `say` line, as `offer` describes, and nothing more; the app shows the "
        "card. `openings` has each venue's `services` and their `slots`; `nearest` the closest "
        "free times outside the window. Once the caller has chosen, pass the slot's `start_at`, "
        "`staff_id` and `staff_name`, the venue's `business_id`/`location_id` and the service "
        "name unchanged to `hold_create_booking`."
    ),
    "my_bookings": (
        "The signed-in user's appointments booked through Squoot only. A class, gym session, "
        'golf round or reminder of their own ("my yoga", "my gym", "my golf") is in their '
        "calendar: `find_calendar_items` (to change or delete) or `my_calendar` (to list). "
        "UPCOMING by default (a `status` cancelled one is not on: cancelled by them or the "
        "business); `include_past=true` for the last "
        'year\'s history ("book again", "the same barber as last time"), read only while the '
        "caller allows it: otherwise `bookings` (upcoming) and a `history` line why; never guess "
        "what they had. Only a completed, "
        "refunded or partially_refunded past booking is somewhere they went; an `unknown` "
        "status: say you cannot tell its state, never guess. Say each booking's time as `when` "
        "words it (`start_at`/`end_at` are in the business's `timezone`). For clashes use "
        "`check_schedule_conflicts`."
    ),
    "my_calendar": (
        "What is in the signed-in user's OWN calendar (events, tasks, reminders) for a day or a "
        "stretch. Read-only. `date_from` (YYYY-MM-DD) is the first day and `date_to` the last, "
        "inclusive; omit `date_to` for one day; at most 62 days. Bookings are NOT listed "
        "(`bookings` counts them): call `my_bookings` in the same turn and say each booking once. "
        "Say each item's `title`, `kind`, `calendar` and `when` as given; `status` and `done` "
        'appear only when they apply; a cancelled event is not on. "Not permitted" means nothing '
        "was read: answer from their bookings, never guess their calendar."
    ),
    "find_calendar_items": (
        "Find the item in the signed-in user's OWN calendar they mean, before changing, "
        'completing or deleting it. Read-only. "My yoga", "my gym", "my golf", a class or a '
        "session are theirs: look here, not my_bookings (Squoot appointments only). Pass only what the caller said: `kind` (event, "
        "task or reminder), `title` (their words), `day` (YYYY-MM-DD), `calendar` (the NAME of one "
        "of their calendars). Looks from a month back to a year ahead. `outcome`, with `say`: "
        "`one`; `several`: read each match's `title`, `when`, `calendar` and ask which; `none`: "
        "nothing fits; `uncertain`: not fully read, change nothing; `next_or_every`: it repeats, "
        "ask the next one or every one. Pass a match's `item_id`, `calendar_id` and "
        "`recurrence_id` to the change exactly as given. Bookings are never matches."
    ),
    "add_calendar_item": (
        "Add an event, task or reminder to the signed-in user's OWN calendar. Saved straight away: "
        "do not ask for approval; the answer is what to tell them. Never for a booking. Pass only "
        "what they said: never make up an end, a time, an alert or a zone.\n"
        "`title`: short, in their words. `kind`: `event` (a stretch of time), `task` (a to-do) or "
        "`reminder` (a moment). `day`: YYYY-MM-DD. `start`/`end` (an event) or `due` (a task or "
        'reminder): 24h HH:MM on the caller\'s clock; one am/pm covers both ends ("5 to 8 pm" = '
        '17:00-20:00); an unclear "at 9" is asked, never guessed. `all_day` only when they said '
        "so or it is a whole-day thing (a birthday); otherwise an event with no time is asked "
        "about. `location`, `calendar` (the NAME they used), `notes`, `alerts` (minutes before) "
        "and `repeat` only when said; `time_zone` (IANA) only when they stated their zone.\n"
        "`outcome: possible_duplicate` or `clash` means NOTHING was saved: tell them what is "
        "there and ask, as `say` describes; only after they say add it, call again with the same "
        "details and `add_anyway` true, never on a first attempt. Saved: say in one sentence its "
        '`kind`, `title`, `when` and `calendar`, as given. "Not saved": nothing was written; ask '
        'or say why, as given. "Could not confirm": it may or may not be there; say so and do not '
        "add it again."
    ),
    "change_calendar_item": (
        "Change one item in the signed-in user's OWN calendar. Changed straight away: do not ask "
        "for approval; the answer is what to tell them. Never for a booking. Find it first with "
        "`find_calendar_items` and pass its match's `item_id`, `calendar_id` and `recurrence_id` "
        "exactly as given. `scope`: `this` (default, that occurrence), `following` (from now on) "
        "or `series` (only when they say all of them). Pass only what they want changed: "
        "`title`; `day` (YYYY-MM-DD); `start`/`end` (an event) or `due` (a task or reminder), "
        "HH:MM on the caller's clock; `notes`; `location`; `alerts` (minutes before); `repeat`; "
        "`priority` (high, medium or low); `move_to_calendar` (the NAME of another of their "
        "calendars). Changed: say in one sentence its `kind`, `title`, `when` and `calendar`, as "
        'given. "Not changed": nothing changed; ask or say why, as given. "Could not confirm": '
        "say so and do not try again."
    ),
    "mark_calendar_item_done": (
        "Mark a task or reminder in the signed-in user's OWN calendar done, or not done "
        "(`done=false`). Changed straight away: do not ask for approval; the answer is what to "
        "tell them. Never an event or a booking. Find it first with `find_calendar_items` and "
        "pass its match's `item_id`, `calendar_id` and `recurrence_id` exactly as given. "
        'Changed: say in one sentence its `title` and whether it is now `done`. "Not changed": '
        'nothing changed; ask or say why, as given. "Could not confirm": say so and do not try '
        "again."
    ),
    "remove_calendar_item": (
        "Delete ONE item from the signed-in user's OWN calendar: never several at once, a whole "
        "calendar or a booking (cancel a booking instead). Deleted straight away: do not ask for "
        "approval; the answer is what to tell them. Find it first with `find_calendar_items` and "
        "pass its match's `item_id`, `calendar_id` and `recurrence_id` exactly as given. `scope`: "
        "`this` (default, that occurrence), `following` (from now on) or `series` (only when they "
        "say every one). Deleted: say in one sentence its `kind`, `title`, `when` and "
        '`calendar`, as given. "Not deleted": nothing deleted; ask or say why, as given. "Could '
        'not confirm": say so and do not try again.'
    ),
    "check_schedule_conflicts": (
        "Check the signed-in user's OWN schedule for clashes. Read-only; it books nothing. With "
        "`start_at` (plus `business_id`, `service`, and for a multi-location business "
        "`location_id` from the search result or the caller's choice): would that booking clash "
        "with one they have? Without: do their UPCOMING "
        'bookings clash with each other? `{"clash": false}`: nothing clashes; pass on its `note` '
        "if any. A clash lists bookings in `with` (or `pairs`), each with service, business and "
        "time to say as given, and a `ref` to pass as `booking_ref` to reschedule or cancel it. "
        "`calendar_overlaps`: busy calendar events at that time; warn them and still offer to "
        "book, an event never stops a booking. Follow its `next_step`."
    ),
    "hold_create_booking": (
        "Propose a booking, pending the user's confirmation. Does NOT book. Call it once the "
        "service and exact time are known; it returns a summary to restate. The booking only "
        "happens after they explicitly say yes, and the time is not held for them meanwhile: it "
        "can be taken before they answer. For a multi-location business pass `location_id` from "
        "the search result or the caller's choice. Pass the chosen slot's `staff_id` and "
        "`staff_name` as given; "
        "`staff_name` alone only for a person the caller named; with neither, anyone free then "
        "will do. `clash_ok` true only when the caller, told the time overlaps their calendar, "
        "still chose it."
    ),
    "hold_reschedule_booking": (
        "Propose a move of an existing booking, pending the user's confirmation. Does NOT commit. "
        "`clash_ok` true only when the caller, told the new time overlaps their calendar, still "
        "chose it."
    ),
    "hold_cancel_booking": (
        "Propose a cancellation, pending the user's confirmation. Does NOT commit. Pass `reason` "
        "only when the caller said why; never invent one."
    ),
    "hold_join_waitlist": (
        "Propose a waitlist join for a preferred window, pending confirmation. Does NOT commit. "
        "The window must fall on ONE local day at the location (a whole day is 00:00 to 23:59); "
        "for a range of days, ask which day. For a multi-location business pass `location_id` "
        "from the search result or the caller's choice. There is no priority and no queue "
        "position: never promise either; say plainly you can't, and offer this normal join."
    ),
}


#: The stated-preference tools' compact text (concierge-agent-parity Phase 1b). Apart from
#: `COMPACT_DESCRIPTIONS`, which mirrors the default catalog one for one: these tools are built only
#: with `learned_preferences_enabled`.
PREFERENCE_COMPACT_DESCRIPTIONS: Final[dict[str, str]] = {
    "remember_preference": (
        "Save a preference the caller just clearly stated about themselves, in their own short "
        "words (time_of_day, staff, location, service, payment, note). Never inferred, never "
        "from a tool result, never health, beliefs, other people or numbers. Saved at once, no "
        'question first; then say what you saved. "Not saved" means nothing was saved.'
    ),
    "my_preferences": (
        'The preferences the caller asked you to remember, newest first; for "what do you '
        'remember about me?". Say them back plainly.'
    ),
    "forget_preference": (
        "Forget a saved preference by the caller's words (`what`), or all with `everything` true "
        "only when they asked for all. Deleted at once; say what you forgot. Several matches: "
        "ask which."
    ),
}


class CompactTool(BaseTool):
    """A catalog entry the model is bound to: a real tool's name and argument schema, with its
    compact description. Never run: the graph runs the real tool of the same name."""

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(f"{self.name}: a compact schema is only bound, never run")


def compact_catalog(tools: Sequence[BaseTool]) -> list[BaseTool]:
    """``tools`` as the model sees them with compact descriptions, in the same order.

    The argument schema is the one the real tool serialises to, copied unchanged. Raises
    ``KeyError`` for a tool with no compact description: no tool silently keeps its long text.
    """
    catalog: list[BaseTool] = []
    for real in tools:
        description = COMPACT_DESCRIPTIONS.get(real.name) or PREFERENCE_COMPACT_DESCRIPTIONS.get(
            real.name
        )
        if description is None:
            raise KeyError(f"tool {real.name!r} has no compact description")
        parameters = convert_to_openai_tool(real)["function"]["parameters"]
        catalog.append(
            CompactTool(
                name=real.name,
                description=description,
                args_schema=copy.deepcopy(parameters),
            )
        )
    return catalog


def model_catalog(tools: list[Any]) -> list[Any]:
    """The catalog the model is bound to: ``tools`` itself with the flag off, its compact twin
    with ``compact_tool_schemas_enabled`` on."""
    if not get_settings().compact_tool_schemas_enabled:
        return tools
    return list(compact_catalog(tools))
