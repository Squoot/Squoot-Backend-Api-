"""The brain's wait lines for a voice turn (voice-gateway-relay-only FR-021).

The relay gateway says only what the brain sends, so a caller who is waiting is spoken to by the
brain, as a ``say`` event: ONE short wait line when the turn has produced no reply text by
``voice_wait_line_after_seconds`` (1.5 s), and ONE check-in at ``voice_check_in_after_seconds``
(30 s, counted from the start of the turn) if it is still working. Nothing more: one ack, then
silence (the old voice path's rule, A3). The first reply text (a ``token`` with words, a ``confirm``
question or an ``error`` message: everything the caller hears as the answer) ends both timers.

Neither line is reply text: they are not in the conversation log, never reach history, and do not
count as the turn's reply. Both are statements about the WAIT, never about the work or its result
(INV-001), and the gateway speaks them verbatim.

**Where the timers live.** :class:`WaitLines` is handed to ``ThreadRuns.stream`` (``api/turns.py``)
and works on the stream's own queue: its timers put a ``say`` into the queue the response reads,
and the run's events are observed as they are put there, so the first reply text cancels the timers
at the source. The response's read path gains no hop: ``stream`` marks a ``confirm`` as heard when
the consumer resumes it, and a wrapper sitting between the two would have delayed that against the
thread's next turn.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable

from concierge.api.events import EventType, sse

WAIT_LINE = "One moment, I'm on it."
"""Said once when a voice turn has no reply text after the first wait."""

CHECK_IN_LINE = "Still working on it, thanks for waiting."
"""Said once when the turn is still working at the check-in time."""

Sleep = Callable[[float], Awaitable[None]]


def carries_reply_text(event: dict[str, str]) -> bool:
    """Whether ``event`` is something the caller hears as the answer: words in a ``token``, a
    ``confirm`` question, an ``error`` message. Tool activity, cards and ``done`` are not."""
    kind = event.get("event")
    if kind == EventType.CONFIRM:
        return True
    if kind not in (EventType.TOKEN, EventType.ERROR):
        return False
    try:
        data = json.loads(event.get("data") or "{}")
    except ValueError:
        return False
    if not isinstance(data, dict):
        return False
    text = data.get("text") if kind == EventType.TOKEN else data.get("message")
    return isinstance(text, str) and bool(text.strip())


class WaitLines:
    """One voice turn's wait line and check-in.

    A timer of zero or less is off. ``sleep`` is injectable so a test drives time itself. Built per
    turn; :meth:`start` arms the timers, :meth:`observe` is told every event the run produces, and
    :meth:`stop` ends whatever is left, however the turn ends (its last event, the client leaving).
    """

    def __init__(
        self, *, wait_after: float, check_in_after: float, sleep: Sleep = asyncio.sleep
    ) -> None:
        self._lines = [
            (after, line)
            for after, line in ((wait_after, WAIT_LINE), (check_in_after, CHECK_IN_LINE))
            if after > 0
        ]
        self._sleep = sleep
        self._tasks: list[asyncio.Task[None]] = []
        self._put: Callable[[dict[str, str]], None] | None = None
        self._spoke = False

    @property
    def spoke(self) -> bool:
        """Whether a line went out: the caller has heard the brain speak this turn."""
        return self._spoke

    def start(self, put: Callable[[dict[str, str]], None]) -> None:
        """Arm the timers; a line that comes due is handed to ``put``. Needs a running loop."""
        self._put = put
        self._tasks = [asyncio.ensure_future(self._say(after, line)) for after, line in self._lines]

    def observe(self, event: dict[str, str]) -> None:
        """The run produced ``event``: reply text ends the timers, anything else leaves them."""
        if self._tasks and carries_reply_text(event):
            self.stop()

    def stop(self) -> None:
        """End the timers that have not fired. Safe to call again."""
        self._put = None
        for task in self._tasks:
            task.cancel()
        self._tasks = []

    async def _say(self, after: float, line: str) -> None:
        await self._sleep(after)
        if self._put is not None:
            self._spoke = True
            self._put(sse(EventType.SAY, {"text": line}))
