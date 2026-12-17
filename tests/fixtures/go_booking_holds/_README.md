# Go booking-hold fixtures (captured from the real handlers, worktree HEAD 8008d849)

Dir: a scratch directory
Shape: {status, headers, body (raw string, exact bytes), request{method,path,headers,body}}. 35 files. Temp test deleted; worktree clean.

## Files (status)
Create hold (201): create_hold_create (Balayage, from-priced, Liam Chen), create_hold_cancel, create_hold_reschedule, create_hold_join_waitlist
Read (200): get_hold, get_hold_committed (includes a `result` key = the stored confirm response)
Confirm: confirm_create 201, confirm_cancel 200, confirm_reschedule 201, confirm_join_waitlist 201, confirm_replay 201 + Idempotent-Replayed: true
Release: delete_204 (204, empty body, no Content-Type), delete_committed_409 (hold_already_committed)
Errors 409: err_slot_taken, err_hold_stale, err_hold_limit_reached, err_inside_cancellation_window, err_already_waiting, err_slot_unavailable
Errors 410: err_hold_expired_410, err_hold_released_410
Errors 422: err_invalid_hold_request, err_idempotency_key_required, err_waitlist_disabled, err_waitlist_window_too_soon, err_start_in_past, err_too_soon, err_beyond_booking_window, err_off_grid, err_location_not_bookable, err_service_not_bookable, err_staff_not_bookable
Errors 404: err_hold_not_found, err_business_not_bookable
Error 403: err_profile_incomplete_403
All error bodies: {"error":"<message>","code":"<code>"} plus trailing newline.

## Fixture data
Business "Bloom Hair Studio" (AUD), location "Fortitude Valley", tz Australia/Brisbane. Services: "Women's Cut & Blow-Dry" 85.00 fixed (price_type 1, 60 min); "Balayage" 220.00 from (price_type 2, 120 min). Staff "Mia Thompson" (default), "Liam Chen". Clock 2026-10-07T09:00Z (19:00 Brisbane); slots 2026-10-08T00:00Z = 10:00 Brisbane. Cancel window 2 h. Waitlist date 2026-10-08, 10:00-12:00. Customer first name "Jane". Cancel reason "Something has come up". IDs are random per run.

## Not captured / caveats
- Slot-check refusals (err_start_in_past ... err_slot_unavailable, and err_slot_taken/err_hold_stale at confirm) use a scripted slot checker (as the Go tests do) returning the real business-package messages/codes (copied from business/clientslot.go). Everything else is real handler + real Postgres.
- Not captured (not requested): err_booking_not_found, err_booking_not_cancellable, err_hold_already_committed on confirm, err_idempotency_key_reused, location_mismatch, invalid_timeslot, date_in_past.
- Waitlist/catalog/listing/availability dependencies are faked in the Go test (settings, listing, staff-offers), same as the repo's own tests.

## Surprises
1. Confirm responses (confirm_*, and `result` inside get_hold_committed) are the stored JSONB: keys are REORDERED and have spaces after `:`/`,` (e.g. `"action": "create", ...`), unlike hold reads/creates which are compact in struct order. Parse, never string-compare. confirm_replay body is byte-identical to confirm_create.
2. Confirm result's `appointment` / `waitlist_entry` are the raw domain objects, not HoldLine-shaped: appointment has id, status (int; 1 pending, 5 cancelled), booking_ref, business_id, customer_id, location_id, start_at, end_at, `services[]` (id, service_id, service_name, staff{id,name}, price, currency, start_at, end_at). No price_type, no top-level `lines`. waitlist_entry has id, date, status 1, services[{service_id,staff_id}], timeslots[{from,to}], created_at, ids.
3. Timestamp offsets are inconsistent: hold create/read use UTC `Z`; confirm_cancel's appointment times and cancelled_at, and waitlist created_at, come back with `+10:00` (location offset). Same instant, different text. Cancel result also has cancelled_at, cancelled_by (int 1), cancellation_reason.
4. Hold bodies HTML-escape `&` as `&` ("Women's Cut & Blow-Dry") - valid JSON, normal after parse.
5. Create-hold body has `location` {id, timezone} only (no name), `business` {id, name}, `ttl_seconds` = full lifetime (300), join_waitlist hold has no top-level start_at/end_at and carries `waitlist{date,timeslots}`.
6. get_hold on a committed hold returns status "committed" with the original hold fields plus `result`.
7. err_hold_expired_410 / released use 410 as specified; err_invalid_hold_request for unknown action is 422.

## Added later (all asserted on status + code)
err_hold_already_committed_confirm 409, err_idempotency_key_reused 409, err_booking_not_found 404, err_booking_not_cancellable 409, err_location_mismatch 422 (location reader faked to report another business), err_invalid_timeslot 422, err_date_in_past 422. AI-request replays are in ai-replay/ (see ai-replay/_RESULT.md).
