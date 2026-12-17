# Go booking-hold fixtures: where they come from

Captured 2026-10-07 from squoot `8008d849` (PR #1308, `booking-hold-commit`): the REAL hold
handlers run on Postgres, with the same fakes the Go repo's own tests use for the catalog,
waitlist settings and the scripted slot checker (see `_README.md`, "Not captured / caveats").

Each `*.json` is `{status, headers, body, request{method, path, headers, body}}`. `body` is the
exact response text Go sent; `tests/unit/test_go_contract_fixtures.py` encodes it as UTF-8 and
serves it through `httpx.MockTransport`. `_README.md` is Go's own note on the shapes and surprises
(stored-JSONB confirm bodies, mixed `Z` / `+10:00` offsets, JSON-escaped `&`).

Ids are random per capture run; the test addresses fixtures by the Bloom Hair Studio world named
in `_README.md`, not by those ids.

## Refreshing

When Go changes a hold response, re-run the capture against the new squoot commit, overwrite
the affected files byte-for-byte, update the commit above, and run
`uv run pytest tests/unit/test_go_contract_fixtures.py`. A fixture the test does not know
(a new file) fails `test_every_fixture_has_an_expected_outcome` until it is given an outcome.
Never hand-edit a fixture body: a rewritten body proves nothing about Go.
