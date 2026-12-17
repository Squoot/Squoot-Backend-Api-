"""One run at a time per thread, and runs that outlive their request (problems 5, 6, 8 and 17).

**A turn is run detached from the request that asked for it.** ``sse-starlette`` cancels a
response's generator the moment its client goes: a push-to-talk press, a cancelled delegation,
the bridge's read timeout, a hang-up, or a deploy's shutdown. With the graph run inside that
generator, the cancellation stopped LangGraph's loop while the node it was running carried on
alone — a search or a hold proposal finished, a commit landed, and nothing was left to save the
result. The thread kept a tool call with no answer (every later model call refused: "the concierge
hit an error"), a hold nobody recorded, or a gate still armed over a booking that exists (a later
"no" then recorded "declined, nothing booked"; 2026-10-09). So the turn runs in its own task here
and the response only listens to it: a client that leaves stops hearing the turn, never the turn.

**One run per thread.** Two runs on one checkpoint read the same state and the last write wins:
two holds proposed and one orphaned, or a second run's model call meeting the first run's tool
call before it was answered. A turn waits for the thread's previous run to finish, then runs
against what that run saved — "actually, four" said mid-search arrives as the next turn, not as a
rival one. The wait is bounded (:data:`TURN_WAIT_SECONDS`) so one stuck run cannot silence the
thread for good. The lock is per process: the agents service runs one task per environment today,
and a second task would need the lock moved to Redis.

**A gate whose question never reached its client is not answerable yet.** A detached run can end
at a gate while nobody is listening, and the realtime agent never learns a confirmation is
pending: its next request — "yes, book it for Tuesday" — would otherwise answer a question the
caller never heard. The ``confirm`` event of every turn is tracked to its client; one that was not
delivered marks the thread, and the next turn re-states the gate exactly as an interrupted turn
does (``_must_restate_gate``).

**Of the taps on one card still waiting for the thread, only the newest runs** (#278). The app can
send a burst of taps on one card (nine on one service menu in eleven seconds, 2026-12-01); run one
after another, each spoke its own reply and was kept in history. A turn handed a card key
(``latest_of``) is dropped when, by the time the thread is free, a newer turn with the same key is
waiting behind it: it never runs, and its stream carries only what ``superseded`` gives it. A turn
already running is never stopped, and a turn with no key (words, typed or spoken) is never dropped.

**Unless the run that armed it settles it first.** A run whose client had already gone when it
reached the gate is told so (``abandoned``) before the thread's next turn may start. Re-stated,
a proposal from a request the caller moved on from held its slot and met their next request in
its place: "find me a dentist" heard "Shall I book the haircut?" (audit 2026-10-14). What
``abandoned`` does is the API's to decide; when it settles the gate, nothing is left to re-state.
"""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import aclosing, asynccontextmanager

from concierge.api.events import EventType, sse
from concierge.api.wait_lines import WaitLines

__all__ = ["DRAIN_SECONDS", "TURN_WAIT_SECONDS", "ThreadRuns"]

logger = logging.getLogger(__name__)

TURN_WAIT_SECONDS = 40.0
"""The longest a turn waits for its thread's previous run before giving up with an ``error``.

Kept under the voice stage's 45 s (``transport.delegation.DEFAULT_DELEGATION_TIMEOUT_SECONDS``, and
the bridge's ``read_timeout`` beside it), which this service cannot import — pipecat is not in its
image. Waiting longer, a turn would start after the agent had spoken its recovery line, a run
nobody hears. Giving up first, the thread says so in an ``error`` the agent still speaks.
``test_interrupt_safety`` fails if the two cross.
"""

DRAIN_SECONDS = 20.0
"""How long shutdown waits for runs whose clients have gone before the checkpointer closes.

Inside ECS's 30 s stop timeout, with room for uvicorn's own grace before it. A run still going
after this is cancelled: the same outcome as before this module, but only on a stuck run.
"""

_ASKED_MARKS = 4096
"""How many threads' last-turn marks :meth:`ThreadRuns.last_reply_asked` keeps (oldest dropped)."""

_BUSY_MESSAGE = "the concierge is still finishing your last request — please try again in a moment"

Turn = Callable[[bool], AsyncGenerator[dict[str, str], None]]
"""One turn's event stream. Told whether the thread's last gate never reached its client."""

Superseded = Callable[[], list[dict[str, str]]]
"""What a tap dropped for a newer tap on its card sends instead of running (its fact line is the
caller's to log): the events that end its stream cleanly."""

Abandoned = Callable[[], Awaitable[bool]]
"""Settle the gate a turn armed after its client had gone, still under the thread's lock. True
when it did, so the next turn has nothing to re-state; False leaves the gate to be re-stated."""


class _ThreadBusy(Exception):
    """The thread's previous run did not finish within :data:`TURN_WAIT_SECONDS`."""


class _Listener:
    """Whether the response a detached turn streams to is still being read, and the turn begun."""

    __slots__ = ("present", "started")

    def __init__(self) -> None:
        self.present = True
        self.started = False


class ThreadRuns:
    """The runs of every thread in this process: serialised per thread, detached from requests.

    Built once per app (``create_app``) and drained by the lifespan before the checkpointer closes.
    """

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}
        self._waiting: dict[str, int] = {}
        self._unheard: dict[str, object] = {}
        # Whether each thread's LAST turn ended with a confirm question (the readback): what a cut
        # fact on the next turn is about. Per process and bounded, oldest forgotten first: a thread
        # with no entry is unknown, and unknown is read the cautious way.
        self._asked: OrderedDict[str, bool] = OrderedDict()
        self._tasks: set[asyncio.Task[None]] = set()
        # The newest turn waiting or running per (thread, card key): an older one with the same
        # key, once the thread is free, does not run. An entry goes when its turn ends.
        self._latest: dict[tuple[str, str], object] = {}

    @property
    def busy(self) -> int:
        """How many runs are still in flight, their clients gone or not."""
        return len(self._tasks)

    async def stream(
        self,
        thread: str,
        turn: Turn,
        *,
        abandoned: Abandoned | None = None,
        wait_lines: WaitLines | None = None,
        latest_of: str | None = None,
        superseded: Superseded | None = None,
    ) -> AsyncIterator[dict[str, str]]:
        """Run ``turn`` on ``thread`` in its own task and yield its events while they are read.

        Closing this generator — the client left — stops the yielding and nothing else: the run
        finishes, its checkpoint is written, and the events nobody reads are dropped. A turn still
        waiting for the thread when its client leaves never starts: run then, nobody would hear
        it, and it could propose a hold the caller never learns of. A run that ends at a gate
        after its client left calls ``abandoned`` before the thread's next turn starts. A turn
        keyed by ``latest_of`` that a newer turn with the same key is waiting behind never runs
        either: its stream gets ``superseded``'s events and ends.
        """
        events: asyncio.Queue[dict[str, str] | None] = asyncio.Queue()
        listener = _Listener()
        token = object()
        finished = False
        latest = (thread, latest_of) if latest_of is not None else None
        if latest is not None:
            self._latest[latest] = token
        if wait_lines is not None:
            # A voice turn's `say` lines go into the same queue, from the start of the response,
            # until the run's first reply text (or the end of this stream) stops them.
            wait_lines.start(events.put_nowait)
        self._start(
            self._drive(
                thread, turn, events, listener, token, abandoned, wait_lines, latest, superseded
            )
        )
        try:
            while (event := await events.get()) is not None:
                yield event
                if event.get("event") == EventType.CONFIRM:
                    self._heard(thread, token)
            finished = True
        finally:
            listener.present = False
            if wait_lines is not None:
                wait_lines.stop()
            if not finished and listener.started:
                logger.info("client left mid-turn (thread=%s); the run continues", thread)
            elif not finished:
                logger.info(
                    "client left before its turn started (thread=%s); it will not run", thread
                )

    def run_detached(self, thread: str, work: Callable[[], Awaitable[None]]) -> None:
        """Run ``work`` on ``thread`` once its previous run has finished, in its own task."""
        self._start(self._exclusive_work(thread, work))

    def forget_unheard(self, thread: str) -> None:
        """The thread's gate is resolved without a turn (a session ended): nothing to re-state."""
        self._unheard.pop(thread, None)
        self._asked.pop(thread, None)

    def last_reply_asked(self, thread: str) -> bool | None:
        """Whether the thread's previous turn ended with a confirm question (the readback), as this
        process saw it: ``None`` when it has not seen one (a restart, another process, a thread
        long idle). The relay gateway's cut fact describes the previous reply, so it only bears on
        a gate when that reply was the question; ``None`` leaves the caller to assume it was."""
        return self._asked.get(thread)

    async def drain(self) -> None:
        """Wait for every run in flight, then cancel any still going after :data:`DRAIN_SECONDS`."""
        if not self._tasks:
            return
        logger.info("waiting for %d run(s) to finish before shutdown", len(self._tasks))
        _, pending = await asyncio.wait(set(self._tasks), timeout=DRAIN_SECONDS)
        for task in pending:
            task.cancel()
        if pending:
            logger.warning("cancelled %d run(s) still going at shutdown", len(pending))
            await asyncio.wait(pending)

    def _start(self, work: Awaitable[None]) -> None:
        task: asyncio.Task[None] = asyncio.ensure_future(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _drive(
        self,
        thread: str,
        turn: Turn,
        events: asyncio.Queue[dict[str, str] | None],
        listener: _Listener,
        token: object,
        abandoned: Abandoned | None = None,
        wait_lines: WaitLines | None = None,
        latest: tuple[str, str] | None = None,
        superseded: Superseded | None = None,
    ) -> None:
        try:
            async with self._exclusive(thread):
                if not listener.present:
                    # Its client left while it waited (``stream`` logged it): never started.
                    return
                if latest is not None and self._latest.get(latest) is not token:
                    # A newer tap on the same card is waiting behind this one: it is the answer.
                    for event in superseded() if superseded is not None else []:
                        events.put_nowait(event)
                    return
                listener.started = True
                unheard = self._unheard.pop(thread, None) is not None
                asked = False
                try:
                    async with aclosing(turn(unheard)) as stream:
                        async for event in stream:
                            if event.get("event") == EventType.CONFIRM:
                                # Unheard until its client has taken it (``stream`` clears this).
                                self._unheard[thread] = token
                                asked = True
                            if wait_lines is not None:
                                wait_lines.observe(event)
                            if listener.present:
                                events.put_nowait(event)
                except BaseException:
                    self._asked.pop(thread, None)  # a turn that did not finish: nothing is known
                    raise
                self._remember_asked(thread, asked)
                if abandoned is not None and not listener.present:
                    await self._settle_abandoned(thread, token, abandoned)
        except _ThreadBusy:
            logger.warning(
                "turn gave up waiting for this thread's previous run (thread=%s)", thread
            )
            events.put_nowait(sse(EventType.ERROR, {"message": _BUSY_MESSAGE}))
        finally:
            if latest is not None and self._latest.get(latest) is token:
                del self._latest[latest]
            events.put_nowait(None)

    async def _exclusive_work(self, thread: str, work: Callable[[], Awaitable[None]]) -> None:
        try:
            async with self._exclusive(thread):
                await work()
        except Exception:
            logger.exception("detached work failed (thread=%s)", thread)

    def _remember_asked(self, thread: str, asked: bool) -> None:
        self._asked[thread] = asked
        self._asked.move_to_end(thread)
        while len(self._asked) > _ASKED_MARKS:
            self._asked.popitem(last=False)

    def _heard(self, thread: str, token: object) -> None:
        if self._unheard.get(thread) is token:
            del self._unheard[thread]

    async def _settle_abandoned(self, thread: str, token: object, abandoned: Abandoned) -> None:
        """The run ended at a gate its client had left before hearing: let ``abandoned`` settle it.

        Under the thread's lock, so the next turn starts from what it decided. A failure leaves the
        gate to be re-stated, as before."""
        if self._unheard.get(thread) is not token:
            return
        try:
            settled = await abandoned()
        except Exception:
            logger.exception("could not settle an unheard gate (thread=%s)", thread)
            return
        if settled:
            self._heard(thread, token)

    @asynccontextmanager
    async def _exclusive(self, thread: str) -> AsyncIterator[None]:
        lock = self._locks.setdefault(thread, asyncio.Lock())
        self._waiting[thread] = self._waiting.get(thread, 0) + 1
        try:
            if lock.locked():
                logger.info("turn waits for this thread's previous run (thread=%s)", thread)
            try:
                async with asyncio.timeout(TURN_WAIT_SECONDS):
                    await lock.acquire()
            except TimeoutError:
                raise _ThreadBusy from None
            try:
                yield
            finally:
                lock.release()
        finally:
            self._waiting[thread] -= 1
            if not self._waiting[thread]:
                del self._waiting[thread]
                del self._locks[thread]
