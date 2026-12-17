-- Make the 8 seeded Brisbane businesses publishable AND BOOKABLE in the LOCAL dev database.
--
-- LOCAL ONLY, NEVER DEV. The deployed dev database (squoot-dev-postgres) is shared, has none of
-- the b1150001..b1150008 fixtures this targets, and has no undo. This script carries no guard
-- against being pointed at it, so check the connection before running it.
--
-- Three gaps in the upstream seed, all of the same kind: every expensive row is present and one
-- cheap prerequisite is missing, so a route that works perfectly answers a truthful nothing.
--
--   * gallery_images -- zero, against MinGalleryImagesForPublish = 3. Owned by the LOCATION
--     (media.owner_type = 2 OwnerTypeLocation, kind = 3 KindGallery), not the business.
--   * fees_consent   -- no business_fees_consent row.
--   * staff_services -- zero rows, against 106 services and 51 active staff (see its own comment
--     below; this is what emptied every client-facing booking route).
--
-- The first two block PUBLISHING: they are two of the seven Publish requirements
-- (squoot_be internal/business/publish.go::requiredCoreCommonMissing), the other five -- name,
-- email, phone, description, address with coordinates, opening hours -- already being satisfied.
-- Because GetListingStatus re-evaluates the required core on every marketplace profile READ and
-- DEMOTES a listed business that fails it, the profile route 404s -- so the concierge can find
-- these businesses in search and then fail to read a single one of them.
--
-- The third blocks BOOKING, one layer further in: the business publishes and its profile reads,
-- but its service menu derives empty, so nothing about it can be priced, staffed or scheduled.
--
-- Each was diagnosed as a missing backend capability before being found to be a missing row.
-- The routes are all there.
--
-- Scope: only the eight b1150001..b1150008 fixtures. The three junk rows in this database
-- (Tester Salon, Tetster, a leftover E2E salon) are incomplete in other ways and are left alone.
-- Idempotent: re-running inserts nothing new.

begin;

create temporary table seeded_locations on commit drop as
select
  b.id   as business_id,
  l.id   as location_id,
  b.owner_user_id
from businesses b
join lateral (
  select lx.id from locations lx where lx.business_id = b.id order by lx.created_at, lx.id limit 1
) l on true
where b.id in (
  'b1150001-0000-4000-8000-000000000001',
  'b1150002-0000-4000-8000-000000000002',
  'b1150003-0000-4000-8000-000000000003',
  'b1150004-0000-4000-8000-000000000004',
  'b1150005-0000-4000-8000-000000000005',
  'b1150006-0000-4000-8000-000000000006',
  'b1150007-0000-4000-8000-000000000007',
  'b1150008-0000-4000-8000-000000000008'
);

-- Three gallery images per location, only where fewer than three exist.
insert into media (business_id, owner_type, owner_id, kind, is_primary, sort_order,
                   original_url, mime_type, size_bytes, width, height)
select s.business_id, 2, s.location_id, 3, false, g.n,
       'https://cdn.example/dev-seed/gallery-' || g.n || '.webp',
       'image/webp', 100, 800, 600
from seeded_locations s
cross join generate_series(0, 2) as g(n)
where (select count(*) from media m
       where m.owner_type = 2 and m.kind = 3 and m.owner_id = s.location_id) < 3;

-- Fees consent, accepted by the business's own owner.
insert into business_fees_consent (business_id, accepted_by_user_id, terms_version)
select s.business_id, s.owner_user_id, 'dev-seed-v1'
from seeded_locations s
where s.owner_user_id is not null
on conflict (business_id) do nothing;

-- Which staff member performs which service, at the business they work for.
--
-- THE THIRD SEED GAP, and the one that silently emptied the whole client-facing booking funnel.
-- `staff_services` shipped with ZERO rows while every other input was populated (106 services,
-- 51 active staff, 1909 shifts, 96 location prices). squoot_be derives a location's bookable
-- menu from three inputs (`internal/business/locationservices.go::availableServicesAt`):
-- staff_services ⋈ staff_locations (who performs what, where), service_location_prices (what is
-- priced there), and service_location_exclusions (what is withdrawn there). The set is purely
-- DERIVED — there is no table that records "service X is available at L" — so an empty
-- staff_services makes that intersection empty no matter how complete the other two are.
--
-- Every client-facing route then gates on that empty set and 404s: the profile's service menu
-- came back `[]`, and `GET /marketplace/businesses/{id}/services/{svcID}/staff` and
-- `.../staff/{staffID}/availability` both refuse an unavailable service before computing
-- anything. That looked exactly like "the backend has no availability route" and was filed as
-- such (Orkateq/squoot#1132); the route exists, is guest-readable, and works — it was being
-- asked about a service the business did not, by this derivation, offer.
--
-- Bookable staff only (`is_bookable`, `status = 2` = StaffStatusActive, not soft-deleted) crossed
-- with online-bookable services of their own business. `duration_minutes` is left NULL on purpose
-- so the service's own duration governs; a per-staff override is a real feature, not a seed
-- default. Idempotent.
insert into staff_services (staff_id, service_id)
select st.id, sv.id
from staff st
join seeded_locations s on s.business_id = st.business_id
join services sv on sv.business_id = st.business_id
where st.is_bookable
  and st.status = 2
  and st.deleted_at is null
  and sv.is_active
  and sv.online_booking_enabled
on conflict do nothing;

-- Listed. The profile route re-checks the required core on read; with the two gaps above filled
-- it now passes, so this sticks instead of being demoted again on the next read.
update businesses set listing_status = 2
where id in (select business_id from seeded_locations);

commit;
