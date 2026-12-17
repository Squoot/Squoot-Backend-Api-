"""Where an eval run's conversations happen: the stub, or the real backend (FR-056..FR-059).

An :class:`EvalEnvironment` is everything the harness needs that differs between the two: how a
repetition's backend is built, who the caller is, which clock the scenarios were authored against,
which scenario directory to load, and what has to be undone afterwards. The stub environment lives
in ``run.py`` (it needs the golden-set clock and the seed planting); this module holds the shape and
the real half, and imports nothing from ``run.py``.

**A real run writes to a real backend, so three things are non-negotiable.**

* It refuses to start against a host that is not on :data:`PERMITTED_HOSTS`, and refuses before
  anything is built or any request made (FR-059). The match is on the parsed host, exactly; a
  look-alike (``api.dev.squoot.com.evil.example``) or a userinfo trick is a different host.
* Everything it creates is undone (FR-057). Per repetition, in a ``finally``: the caller's bookings
  and waitlist are read before the run; afterwards every booking and waitlist entry that is new
  (seen being committed, or present now and absent before) is removed. A booking is cancelled the
  way the product cancels one, through a proposal and a commit, because the backend offers no other
  road. A waitlist entry is deleted, and one that is already gone counts as removed.
* A teardown that fails is recorded, never raised (FR-058): the harness must still finish the run
  and write its record, and the record is where a person learns what is left over to clean up.
"""

from __future__ import annotations

import hashlib
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from concierge.evals.scenario import ScenarioDefinition
from concierge.tools.backend import BookingBackend
from concierge.tools.contracts import Booking, BookingStatus, HoldAction, WaitlistEntry
from concierge.tools.principal import Principal

#: The only hosts a real run may talk to. Exact match on the parsed URL's host.
PERMITTED_HOSTS: frozenset[str] = frozenset({"api.dev.squoot.com", "localhost", "127.0.0.1"})

#: Where the real-backend scenarios live, apart from the golden set: they name a live business.
REAL_SCENARIOS_DIR = Path(__file__).resolve().parent / "scenarios_real"

#: The caller's own zone for a real run, and the one "the day" in a scenario is spoken in.
REAL_TIMEZONE = "Australia/Brisbane"

#: How far out a real scenario books. Beyond the backend's 24 hour cancellation window with room to
#: spare, so the teardown's cancel is never refused for being too late.
REAL_DAYS_AHEAD = 3

ENV_BASE_URL = "CONCIERGE_TEST_BACKEND_BASE_URL"
ENV_TOKEN = "CONCIERGE_TEST_CALLER_A_TOKEN"
ENV_USER_ID = "CONCIERGE_TEST_CALLER_A_USER_ID"
ENV_BUSINESS = "CONCIERGE_TEST_EVAL_BUSINESS"
ENV_SERVICE = "CONCIERGE_TEST_EVAL_SERVICE"

_REQUIRED_ENV = (ENV_BASE_URL, ENV_TOKEN, ENV_USER_ID, ENV_BUSINESS, ENV_SERVICE)

_ACTIVE = frozenset({BookingStatus.PENDING, BookingStatus.CONFIRMED})

#: One teardown failure as it lands in the run record.
TeardownFailure = dict[str, str]


class EvalEnvironmentError(ValueError):
    """The requested environment cannot be built: missing settings, or a host not permitted."""


class RepetitionSession(Protocol):
    """One repetition's backend and the undoing of what it did."""

    @property
    def backend(self) -> BookingBackend: ...

    async def teardown(self) -> list[TeardownFailure]: ...


@dataclass(frozen=True)
class EvalEnvironment:
    """What differs between a stub run and a real one."""

    name: Literal["stub", "real"]
    principal: Principal
    scenario_dir: Path
    #: Pin the wall-clock reads on the tool path to the golden-set clock (stub only).
    pin_clock: bool
    #: ``{{key}}`` values a scenario file may use (real only).
    placeholders: Mapping[str, str]
    #: A scenario that plants stub-only fixtures is refused where they cannot be planted.
    allow_seed_bookings: bool
    #: A fresh backend, as a repetition would be given one.
    new_backend: Callable[[], Any]
    #: Open a repetition: the backend it runs on, and the teardown for it.
    begin: Callable[[ScenarioDefinition], Awaitable[RepetitionSession]]


@dataclass
class StubSession:
    """A stub repetition: its own throwaway backend, nothing to undo."""

    backend: BookingBackend

    async def teardown(self) -> list[TeardownFailure]:
        return []


class CapturingBackend:
    """The real backend, remembering what each commit produced.

    Every other attribute is the wrapped backend's own, so the graph sees the backend it always
    saw. Only a commit that SUCCEEDED is remembered: that is what a run created.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.committed: list[Booking | WaitlistEntry] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def confirm_hold(
        self, principal: Principal, hold_id: str, idempotency_key: str
    ) -> Booking | WaitlistEntry:
        result: Booking | WaitlistEntry = await self._inner.confirm_hold(
            principal, hold_id, idempotency_key
        )
        self.committed.append(result)
        return result


def _short(exc: BaseException) -> str:
    text = str(exc).strip() or type(exc).__name__
    return text[:160]


def _teardown_key(subject: str, hold_id: str) -> str:
    digest = hashlib.sha256(f"{subject}:{hold_id}".encode()).hexdigest()
    return f"sq-teardown-{digest[:24]}"


class RealSession:
    """One real repetition: snapshot before, undo what is new after."""

    def __init__(self, http: Any, principal: Principal) -> None:
        self._http = http
        self._principal = principal
        self.backend: CapturingBackend = CapturingBackend(http)
        self._before_bookings: set[str] | None = None
        self._before_waitlist: set[str] | None = None
        self._failures: list[TeardownFailure] = []

    def _fail(self, kind: str, ref: str, exc: BaseException | str) -> None:
        reason = exc if isinstance(exc, str) else _short(exc)
        self._failures.append({"kind": kind, "ref": ref, "reason": reason})

    async def start(self) -> None:
        """Read what the caller has now. A snapshot that fails is recorded, and the teardown then
        undoes only what it saw being committed."""
        try:
            self._before_bookings = {
                b.booking_ref for b in await self._http.my_bookings(self._principal)
            }
        except Exception as exc:
            self._fail("booking", "snapshot-before", exc)
        try:
            self._before_waitlist = set(await self._http.my_waitlist_entry_ids(self._principal))
        except Exception as exc:
            self._fail("waitlist", "snapshot-before", exc)

    async def teardown(self) -> list[TeardownFailure]:
        """Undo every booking and waitlist entry this repetition created. Never raises."""
        try:
            await self._undo_bookings()
        except Exception as exc:
            self._fail("booking", "teardown", exc)
        try:
            await self._undo_waitlist()
        except Exception as exc:
            self._fail("waitlist", "teardown", exc)
        return list(self._failures)

    async def _undo_bookings(self) -> None:
        captured = {b.booking_ref: b for b in self.backend.committed if isinstance(b, Booking)}
        after: dict[str, Booking] | None = None
        try:
            after = {b.booking_ref: b for b in await self._http.my_bookings(self._principal)}
        except Exception as exc:
            self._fail("booking", "snapshot-after", exc)

        candidates = dict(captured)
        if after is not None and self._before_bookings is not None:
            for ref, booking in after.items():
                if ref not in self._before_bookings:
                    candidates.setdefault(ref, booking)

        for ref, seen in candidates.items():
            current: Booking | None = seen
            if after is not None:
                # What the caller's schedule says now beats what a commit said earlier: a booking
                # this run rescheduled or cancelled is already not active.
                current = after.get(ref)
            if current is None or current.status not in _ACTIVE:
                continue
            await self._cancel(ref, current.appointment_id or seen.appointment_id)

    async def _cancel(self, ref: str, appointment_id: str | None) -> None:
        if not appointment_id:
            self._fail("booking", ref, "no appointment id to cancel it by")
            return
        hold_id: str | None = None
        try:
            hold = await self._http.create_hold(
                self._principal, HoldAction.CANCEL, appointment_id=appointment_id
            )
            hold_id = hold.hold_id
            await self._http.confirm_hold(
                self._principal, hold_id, _teardown_key(appointment_id, hold_id)
            )
        except Exception as exc:
            self._fail("booking", ref, exc)
            if hold_id is not None:
                try:
                    await self._http.release_hold(self._principal, hold_id)
                except Exception:  # the hold simply lapses
                    pass

    async def _undo_waitlist(self) -> None:
        captured = [
            e.waitlist_entry_id for e in self.backend.committed if isinstance(e, WaitlistEntry)
        ]
        after: set[str] | None = None
        try:
            after = set(await self._http.my_waitlist_entry_ids(self._principal))
        except Exception as exc:
            self._fail("waitlist", "snapshot-after", exc)

        ids = list(dict.fromkeys(captured))
        if after is not None and self._before_waitlist is not None:
            ids += sorted(after - self._before_waitlist - set(ids))

        for entry_id in ids:
            try:
                await self._http.leave_waitlist(self._principal, entry_id)
            except Exception as exc:
                self._fail("waitlist", entry_id, exc)


def check_permitted_host(base_url: str) -> None:
    """Refuse a base URL whose host is not permitted, before anything is built (FR-059)."""
    try:
        parsed = urlsplit(base_url)
        host = (parsed.hostname or "").lower()
    except ValueError as exc:
        raise EvalEnvironmentError(f"{ENV_BASE_URL} is not a URL: {exc}") from exc
    if parsed.scheme not in ("http", "https") or host not in PERMITTED_HOSTS:
        raise EvalEnvironmentError(
            f"refusing to run against host {host or base_url!r}: a real eval run writes bookings, "
            f"so it may only target {sorted(PERMITTED_HOSTS)}"
        )


def scenario_date(now: datetime, *, days_ahead: int = REAL_DAYS_AHEAD) -> str:
    """The day a real scenario books on, as a caller says it: "Saturday 10 October"."""
    local = now.astimezone(ZoneInfo(REAL_TIMEZONE)) + timedelta(days=days_ahead)
    return f"{local:%A} {local.day} {local:%B}"


def real_environment(
    environ: Mapping[str, str],
    *,
    transport: Any = None,
    now: datetime | None = None,
    scenario_dir: Path = REAL_SCENARIOS_DIR,
) -> EvalEnvironment:
    """Build the real-backend environment from the test settings, or refuse.

    Nothing is constructed and no request is made unless every setting is present and the host is
    permitted. ``transport`` is for tests; a real run uses the client's own.
    """
    missing = [name for name in _REQUIRED_ENV if not environ.get(name)]
    if missing:
        raise EvalEnvironmentError(
            f"--backend real needs these set: {', '.join(missing)} "
            "(the same test settings the live suite reads, plus the business and service to book)"
        )
    base_url = environ[ENV_BASE_URL]
    check_permitted_host(base_url)

    from concierge.tools.backend_http import HttpBackend

    principal = Principal(user_id=environ[ENV_USER_ID], access_token=environ[ENV_TOKEN])
    http = HttpBackend(base_url=base_url, transport=transport)
    placeholders = {
        "business": environ[ENV_BUSINESS],
        "service": environ[ENV_SERVICE],
        "date": scenario_date(now or datetime.now(UTC)),
    }

    async def begin(_definition: ScenarioDefinition) -> RepetitionSession:
        session = RealSession(http, principal)
        await session.start()
        return session

    return EvalEnvironment(
        name="real",
        principal=principal,
        scenario_dir=scenario_dir,
        pin_clock=False,
        placeholders=placeholders,
        allow_seed_bookings=False,
        new_backend=lambda: http,
        begin=begin,
    )


__all__ = [
    "PERMITTED_HOSTS",
    "REAL_SCENARIOS_DIR",
    "CapturingBackend",
    "EvalEnvironment",
    "EvalEnvironmentError",
    "RealSession",
    "RepetitionSession",
    "StubSession",
    "TeardownFailure",
    "check_permitted_host",
    "real_environment",
    "scenario_date",
]
