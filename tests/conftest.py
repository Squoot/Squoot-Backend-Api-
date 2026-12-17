"""Suite-wide fixtures."""

from __future__ import annotations

import gc
from collections.abc import Callable, Iterator
from datetime import datetime, tzinfo
from typing import Self

import pytest

from concierge.location import reset_last_location_store, reset_nudge_ledger
from concierge.tools import capabilities
from concierge.voice_greeting import reset_voice_greetings
from tests._hermetic_settings import make_hermetic


def pytest_configure(config: pytest.Config) -> None:
    """No test reads a setting from the developer's machine: neither the repo's ``.env`` nor a
    ``CONCIERGE_`` (or Langfuse, or TypeSafe) variable in the shell (``_hermetic_settings``).

    A hook rather than a fixture because it must run before collection: ``concierge.api`` and the
    transport runner build their ``app`` — and so read the settings — while a test module is
    importing them, which is before the first fixture. The suite's own opt-ins
    (``CONCIERGE_TEST_*``) stay: they choose which tests run.
    """
    make_hermetic()


@pytest.fixture
def pin_capability_clock(monkeypatch: pytest.MonkeyPatch) -> Callable[[datetime], None]:
    """Pin the capability layer's wall clock (``capabilities.datetime``, the read the eval's
    ``pinned_clock`` pins) to a given instant, for a test whose spoken output depends on today:
    a clash names its year only when that is not the current one, so an unpinned exact string
    would change on the first of January.
    """

    def pin(instant: datetime) -> None:
        class _Pinned(datetime):
            @classmethod
            def now(cls, tz: tzinfo | None = None) -> Self:
                moment = instant.astimezone(tz) if tz is not None else instant
                return cls.fromtimestamp(moment.timestamp(), tz=moment.tzinfo)

        monkeypatch.setattr(capabilities, "datetime", _Pinned)

    return pin


@pytest.fixture(autouse=True)
def _no_earlier_garbage_in_a_loop_stall_budget(request: pytest.FixtureRequest) -> Iterator[None]:
    """A test that bounds how long the event loop stalls (its module sets ``_MAX_STALL_SECONDS``)
    measures what its own code does, not a full collection of the garbage every earlier test left:
    late in the suite that collection pauses ~200 ms locally and ~400 ms on CI, against a 20 ms
    budget. The heap is collected and frozen first, so a collection during the test scans only
    what the test itself made; it is unfrozen afterwards.
    """
    if not hasattr(request.module, "_MAX_STALL_SECONDS"):
        yield
        return
    gc.collect()
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()


@pytest.fixture(autouse=True)
def _fresh_last_location_store() -> Iterator[None]:
    """The last-known location store is process-wide state, like the handle store: a position one
    test's turn remembered must not become another test's "last known" and silently turn a
    no-location case into a located one. Cleared (rebuilt lazily as in-memory) around every test,
    with the nudge ledger beside it: a tip one test gave must not silence the next test's.
    """
    reset_last_location_store()
    reset_nudge_ledger()
    reset_voice_greetings()
    yield
    reset_last_location_store()
    reset_nudge_ledger()
    reset_voice_greetings()
