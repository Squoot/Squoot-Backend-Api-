# Conventions

The conventions the code follows, each with a file that shows it.

## Naming

- Modules and packages are `snake_case`: `src/concierge/tools/backend_http.py`, `src/concierge/transport/gate_answer.py`.
- Classes are `PascalCase`: `Principal`, `HttpBackend` (`src/concierge/tools/backend_http.py`).
- Exceptions end in `Error` for the general cases (`BackendError` in `src/concierge/tools/backend.py`, `ToolDisabledError` in `src/concierge/tools/capabilities.py`). Specific refusals are named for the outcome: `SlotTaken`, `HoldExpired`, `CommitOutcomeUnknown` (`src/concierge/tools/backend.py:88-102`).
- Functions and variables are `snake_case`; module-private helpers start with `_`: `_caller_location` (`src/concierge/tools/__init__.py:155`), `_write_refusal` (`src/concierge/tools/backend_http.py:326`).
- Constants are `UPPER_SNAKE_CASE`: `PRINCIPAL_CONFIG_KEY` (`src/concierge/tools/principal.py`), `BUG_CLASS_CODES` and `REFUSALS` (`src/concierge/tools/refusals.py`).
- Enums that mirror a backend `smallint` are `IntEnum` with the backend's values; string modes are `StrEnum` (`StaffRole`, `PrincipalMode` in `src/concierge/tools/principal.py`).
- Settings env vars use the `CONCIERGE_` prefix (`src/concierge/config/__init__.py`); test-only variables use `CONCIERGE_TEST_` (`tests/integration/test_backend_http_live.py:49`).

## Errors

- A backend refusal the model can recover from is a `BackendError` subclass. Its message is a recovery instruction, and `code` keeps the backend's refusal code for logs and tests, never for the model (`src/concierge/tools/backend.py:73-85`).
- Refusal codes map to a class and a fixed sentence in one table, shared by the stub and the HTTP client. The backend's own detail text is never forwarded; an unknown code gets the generic sentence (`src/concierge/tools/refusals.py`).
- Tool errors are returned to the model as text, not raised. `PermissionError` is not caught: a missing principal is a system fault (`build_tools` in `src/concierge/tools/__init__.py:892`).
- Tools fail closed: no verified principal raises `PermissionError("no verified principal in config — refusing to act")` (`src/concierge/tools/__init__.py:85`).
- A store outage that must not break a turn is caught broadly with a reasoned `noqa`, and reads as the absent state (`src/concierge/tools/__init__.py:172`).
- The HTTP layer raises `HTTPException` with a short `detail` and logs through a module logger first (`src/concierge/api/__init__.py:262-265`).
- Each module logs through `logger = logging.getLogger(__name__)` (`src/concierge/api/__init__.py:94`).

## Tests

- Tests live under `tests/` and match `^tests/.*(^|/)test_[^/]*\.py$`. The framework is pytest with pytest-asyncio in `auto` mode, so `async def test_...` needs no marker (`pyproject.toml:105-108`).
- Test names read as a sentence of the behaviour: `test_write_pauses_at_the_gate_and_commits_nothing` (`tests/unit/test_gate.py:70`).
- A test module opens with a docstring saying what it proves and which spec ids (FR, INV, TC) it covers (`tests/unit/test_gate.py:1-6`).
- Suite-wide fixtures are in `tests/conftest.py`. Autouse fixtures reset process-wide state around every test (`_fresh_last_location_store`).
- The suite reads no setting from the developer's machine. `pytest_configure` in `tests/conftest.py` closes both sources before collection (`tests/_hermetic_settings.py`): no test reads the repo's `.env`, and none reads a `CONCIERGE_` (or Langfuse, TypeSafe) variable from the shell. A test that needs a setting sets it (`monkeypatch.setenv`, `Settings(...)`). An interpreter a test starts inherits the cleaned environment but reads `.env` itself, so it starts outside the repo (`tests/unit/test_audit_runner_jitter_wiring.py`). `CONCIERGE_TEST_*` opt-ins stay: they choose which live tier runs.
- Unit tests are in `tests/unit/`, with shared helpers in underscore modules (`tests/unit/_helpers.py`, `tests/unit/_fake_http.py`). Graph tests build the real graph with `build_graph(backend, checkpointer=InMemorySaver(), model_factory=...)`, a `StubBackend` and a scripted model that replays fixed `AIMessage`s and counts calls (`tests/unit/test_gate.py:46-74`).
- Integration tests are in `tests/integration/`. `test_redis_durability.py` needs a RediSearch-capable Redis at `CONCIERGE_TEST_REDIS_URL` and skips with the reason and a `docker run` hint when none is reachable (`tests/integration/test_redis_durability.py:74-80`). The live-backend tests skip with a stated reason unless `CONCIERGE_TEST_*` variables are set; the write suite needs `CONCIERGE_TEST_WRITES=1`, an allowlisted host, and cleans up its bookings in `finally` (`tests/integration/test_backend_http_writes_live.py`).
- Recorded backend responses are JSON fixtures in `tests/fixtures/go_booking_holds/`.
- There are no browser tests.

The commands are in the Testing part of [CONVENTIONS.md](CONVENTIONS.md#testing).

## Comments

- Every module opens with a docstring that explains the design and the why, citing spec ids and ADRs (`src/concierge/tools/principal.py:1-10`, `src/concierge/textline/__init__.py`).
- Classes and functions carry docstrings that state the contract and its hazards, such as why an enum's values must match the backend (`StaffRole`, `src/concierge/tools/principal.py:18-35`).
- Inline comments record workarounds and verified facts, such as `httpx.TimeoutException` not subclassing `TimeoutError` (`src/concierge/tools/backend_http.py:2105-2106`).
- Dependency lines in `pyproject.toml` carry a comment saying why the dependency is there.

## Formatting and lint

- Ruff formats and lints. Configuration is in `pyproject.toml`: line length 100, target `py312`, rules `E`, `F`, `I`, `UP`, `B`, `ASYNC`. `E501` is ignored because the formatter owns line length. `.claude` is excluded.
- `_spec/ruff.toml` extends the root config so stored test copies under `_spec/` treat `tests` as first-party.
- mypy runs strict on the `concierge` package from `src`, with `disallow_any_generics = false`. Only `typesafe_sdk` is allowed missing imports (`pyproject.toml:87-103`).
- Modules start with `from __future__ import annotations` (`src/concierge/tools/refusals.py:15`).

## Dependencies

- Add one with `uv add {packages}`; `uv.lock` is committed and setup installs it frozen.
- Optional groups are extras in `pyproject.toml`: `dev` (test and lint tools), `voice` (Pipecat; required for tests and mypy), `decisions` (optional vendor SDK, imported only by `concierge.decisions`).
