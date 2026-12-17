"""What the caller heard of each brain reply, as this stage plays it (problems 10 and 14,
2026-10-09).

The brain keeps a voice reply as the text it sent, under the turn id this stage named
(``api/heard.py``). Only this stage knows how much of that the caller heard, and it says so on the
next brain turn: ``X-Replies-Heard`` reports each earlier reply the caller did not hear to the end,
as how many of the characters it was sent they heard (``BrainBridge.iter_turn``'s
``replies_heard``). A reply heard in full is not reported. A report that never reached the brain is
sent again with the next turn, and the brain applies each one once.

:class:`ReplyPlayback` hands a reply to the vendor, which speaks it in one
response. The first bot speech to start after the hand-over carries it — the rule
:class:`~concierge.transport.gate_answer.VerbatimTranscriptTracker` applies to the gate's question.
Speech that stops uncut was heard in full. A press cuts it, and how far it got is estimated from how
long it played, at :data:`HEARD_CHARS_PER_SECOND`: low on purpose, since a reply cut a little early
only has the model say again what the caller may have heard, while the other way tells it the caller
heard what they did not. A delegation that is cancelled, times out or drops was never spoken — its
recovery line was. (The cascade's per-sentence ``SpeechLedger`` went with the cascade,
2026-10-12.)

**Speech in a gap is not heard (T-14, #198, FR-017/FR-018/FR-042).** Speech whose playback
overlapped a **gap** -- from the call's last sign of life before a media-down moment to the restore
that follows -- or a client-reported audio interruption (:class:`PlaybackGaps`) was not heard, however
it ended. The path is declared dead only 3 s after the last sign of life, so a reply that stopped
uncut inside those 3 s has already settled as heard when the gap opens: :class:`ReplyPlayback` keeps
the replies it settled lately and re-classifies them when a gap opens behind them
(:meth:`ReplyPlayback.gap_opened`), a ``reply_unheard`` step.

**Re-speaking what was missed (T-16, #200).** The text each reply handed to the vendor is kept
(:meth:`ReplyPlayback.handed_over`), so :meth:`ReplyPlayback.latest_unheard` can name the latest
reply the caller did not hear to the end, and :meth:`ReplyPlayback.respeaking` expects its text to
play again as that reply. A re-speak heard in full takes the reply's pending report back (FR-081): the
brain keeps it whole. One cut stays unheard. Only the *latest* reply is ever offered (FR-053): an
earlier one the caller missed and the conversation moved on from is not said out of order.

``call_flow`` is the call's recorder: each reply settled is a ``reply_played`` step (counts only).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from concierge.observability.conversation_log import ConversationRecorder

__all__ = ["HEARD_CHARS_PER_SECOND", "PlaybackGaps", "ReplyPlayback"]

HEARD_CHARS_PER_SECOND = 12.0
"""How fast the realtime agent is taken to speak a reply, when a press cuts it: about 120 words a
minute, under the 150 or so a voice agent speaks at, so a cut reply errs towards less heard."""


_SPANS_REMEMBERED_SECONDS = 300.0
"""How long a closed gap or interruption is kept to judge speech that was still playing."""

_MISSED_REMEMBERED = 64
_SAID_REMEMBERED = 16
"""How many handed-over replies' texts are kept for a re-speak (T-16)."""

_SETTLED_REMEMBERED = 16
_SETTLED_REMEMBERED_SECONDS = 120.0
"""Replies settled as heard in full are kept this many / this long, so a gap that opens behind them
(declared dead 3 s after the last sign of life) can take them back."""


@dataclass(slots=True)
class _Span:
    start: float
    end: float | None = None
    """``None`` while the span is still open."""


class PlaybackGaps:
    """When the caller could not have heard the bot, on ``time.monotonic`` (T-14, #198).

    Two kinds of span, both "not heard": a **gap** (the call's last sign of life before a media-down
    moment, to the restore that follows) and a client-reported **audio interruption** (RTVI
    ``audio_interruption`` ``began`` .. ``ended``). Owned by the call's grace window
    (``runner._GraceWindow.gaps``) and shared with the playback trackers, which ask
    :meth:`first_overlap` when speech stops and are told when a span opens (:meth:`listen`) so
    speech that already settled behind its start can be taken back.

    One clock only: callers hand in monotonic times (the runner converts the ping stamp, which
    Pipecat keeps on ``time.time``, to an age before it reaches here -- the two clocks are never
    compared). Holds no identity and no address.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._spans: list[_Span] = []
        self._gap: _Span | None = None
        self._interruption: _Span | None = None
        self._listeners: list[Callable[[float], None]] = []
        self._restore_listeners: list[Callable[[], None]] = []

    def listen_restored(self, listener: Callable[[], None]) -> None:
        """``listener()`` runs whenever a gap closes (the path was restored) or a client-reported
        audio interruption ends (T-16, #200): the moments the caller can hear again, when what they
        missed is said again. After the span's end is recorded, so a judgement made from the
        listener sees the span closed."""
        self._restore_listeners.append(listener)

    def _restored(self) -> None:
        for listener in list(self._restore_listeners):
            listener()

    def listen(self, listener: Callable[[float], None]) -> None:
        """``listener(start)`` runs whenever a span opens, ``start`` being where it begins."""
        self._listeners.append(listener)

    def open_gap(self, start: float) -> None:
        """A media-down moment: the gap runs from ``start`` (the last sign of life) until
        :meth:`close_gap`. A gap already open keeps its start."""
        if self._gap is None:
            self._gap = self._open(start)

    def close_gap(self) -> None:
        """The path was restored."""
        if self._gap is not None:
            self._gap.end = self._clock()
            self._gap = None
            self._restored()

    def interruption(self, began: bool) -> None:
        """The client reported an audio interruption ``began`` (or ``ended``)."""
        if began and self._interruption is None:
            self._interruption = self._open(self._clock())
        elif not began and self._interruption is not None:
            self._interruption.end = self._clock()
            self._interruption = None
            self._restored()

    def _open(self, start: float) -> _Span:
        now = self._clock()
        self._spans = [
            s for s in self._spans if s.end is None or s.end > now - _SPANS_REMEMBERED_SECONDS
        ]
        span = _Span(start)
        self._spans.append(span)
        for listener in list(self._listeners):
            listener(start)
        return span

    def first_overlap(self, start: float, end: float) -> float | None:
        """Where speech playing from ``start`` to ``end`` first falls in a span, or ``None``."""
        found: float | None = None
        for span in self._spans:
            if span.start < end and (span.end is None or span.end > start):
                at = max(start, span.start)
                found = at if found is None else min(found, at)
        return found


class _Replies:
    """Reports waiting to be sent, and the ``reply_played`` step each reply settles with."""

    def __init__(self, call_flow: ConversationRecorder | None) -> None:
        self.call_flow = call_flow
        self._reports: dict[str, int] = {}
        self.missed: dict[str, None] = {}
        """Replies the caller did not hear to the end, oldest first, until one is heard in full
        (T-16). Unlike ``_reports`` it is not consumed by :meth:`take`."""

    def _missed(self, turn_id: str) -> None:
        self.missed.pop(turn_id, None)
        self.missed[turn_id] = None
        while len(self.missed) > _MISSED_REMEMBERED:
            del self.missed[next(iter(self.missed))]

    def settle(self, turn_id: str, *, received: int, heard: int, completed: bool) -> None:
        """``turn_id``'s reply is done playing: report it unless the caller heard all of it."""
        if received == 0 and completed:
            return  # a turn that sent no reply (it asked a gate): nothing was kept as said
        heard = min(heard, received)
        if self.call_flow is not None:
            self.call_flow.flow(
                "reply_played",
                turn_id=turn_id,
                received_chars=received,
                heard_chars=heard,
                completed=completed,
            )
        if heard < received or not completed:
            # Not completed: the brain may have kept more than this stage received.
            self._reports[turn_id] = heard
            self._missed(turn_id)
        else:
            # Heard in full -- a re-speak of a reply missed earlier (T-16, FR-081): the report that
            # was waiting for the next turn is taken back, so the brain keeps the reply whole.
            self._reports.pop(turn_id, None)
            self.missed.pop(turn_id, None)

    def unheard(self, turn_id: str, *, received: int, heard: int) -> None:
        """``turn_id``'s reply settled as heard in full, and a gap has since opened behind it."""
        self._missed(turn_id)
        if turn_id in self._reports:
            return
        if self.call_flow is not None:
            self.call_flow.flow(
                "reply_unheard", turn_id=turn_id, received_chars=received, heard_chars=heard
            )
        self._reports[turn_id] = heard

    def take(self) -> dict[str, int]:
        reports, self._reports = self._reports, {}
        return reports

    def restore(self, reports: Mapping[str, int]) -> None:
        """Send ``reports`` again with the next turn: the turn they went with may not have reached
        the brain."""
        self._reports = {**reports, **self._reports}


@dataclass(slots=True)
class _Handed:
    """One brain turn's reply on the realtime path."""

    turn_id: str
    received: int = 0
    """Characters of the turn's ``token`` text."""


@dataclass(slots=True)
class _Said:
    """What was handed to the vendor for one reply (T-16): its text, and the characters of it the
    brain kept (``_Handed.received``)."""

    text: str
    received: int
    spoken: str = ""
    """The vendor's output-audio transcript of the reply's first delivery (T-17, #201), once it is
    in: what a re-speak says, ahead of ``text``. Never logged."""


@dataclass(slots=True)
class _Settled:
    """A reply that settled as heard in full, until a gap could still take it back."""

    turn_id: str
    received: int
    started: float
    ended: float


@dataclass(slots=True)
class ReplyPlayback:
    """The realtime path's account of which brain replies the caller heard (module docstring).

    Shared like :class:`~concierge.transport.gate_answer.VerbatimTranscriptTracker`, which owns
    one and passes it the playback it observes; the two brain tools tell it about their turns.

    A bot stop while the vendor is still generating is a stall, not the end — the tracker's rule
    for the gate's question. The replies playing stay unsettled: the rest of their speech resumes
    and ends at the next stop, or the vendor finishes with nothing more to play
    (:meth:`response_done`) and they were heard in full; a press first cuts them where the stall
    did. The stall's silence played nothing, so the estimate never counts it.
    """

    call_flow: ConversationRecorder | None = None
    clock: Callable[[], float] = field(default=time.monotonic, repr=False)
    chars_per_second: float = HEARD_CHARS_PER_SECOND
    _replies: _Replies = field(init=False, repr=False)
    _turns: dict[str, _Handed] = field(default_factory=dict, repr=False)
    _due: list[_Handed] = field(default_factory=list, repr=False)
    """Replies handed to the vendor whose speech has not started."""
    _playing: list[_Handed] = field(default_factory=list, repr=False)
    _started_at: float = 0.0
    _stalled_at: float | None = None
    """When the speech of the replies playing stalled, while it is stalled."""
    gaps: PlaybackGaps | None = field(default=None, repr=False)
    """Where the caller could not have heard the bot (T-14); speech overlapping one is not heard."""
    _settled: list[_Settled] = field(default_factory=list, repr=False)
    _said: dict[str, _Said] = field(default_factory=dict, repr=False)
    """The text of the latest replies handed to the vendor, oldest first (T-16)."""
    on_handed: Callable[[str, str], None] | None = field(default=None, repr=False)
    """``on_handed(turn_id, text)`` runs as each reply is handed over: how the gate tracker learns
    the text of a gate's first question (T-16)."""

    def __post_init__(self) -> None:
        self._replies = _Replies(self.call_flow)
        gaps, self.gaps = self.gaps, None
        if gaps is not None:
            self.attach(gaps)

    def attach(self, gaps: PlaybackGaps) -> None:
        """Judge speech against ``gaps`` (T-14): once, whatever order things were built in."""
        if self.gaps is gaps:
            return
        self.gaps = gaps
        gaps.listen(self.gap_opened)

    def gap_opened(self, start: float) -> None:
        """A gap or interruption begins at ``start``: replies that settled as heard in full but
        ended after it were not (T-14, FR-017). The path is declared dead 3 s after the last sign of
        life, so these settled before anyone knew. Heard is what played before ``start``."""
        kept: list[_Settled] = []
        for rec in self._settled:
            if rec.ended > start:
                before = max(0.0, start - rec.started)
                heard = max(0, min(rec.received - 1, int(before * self.chars_per_second)))
                self._replies.unheard(rec.turn_id, received=rec.received, heard=heard)
            else:
                kept.append(rec)
        self._settled = kept

    def begun(self, turn_id: str) -> None:
        """A brain turn ``turn_id`` was submitted."""
        self._turns[turn_id] = _Handed(turn_id)

    def received(self, turn_id: str, text: str) -> None:
        """One of its ``token`` events' text."""
        turn = self._turns.get(turn_id)
        if turn is not None:
            turn.received += len(text)

    def handed_over(self, turn_id: str, text: str = "") -> None:
        """Its reply, ``text`` exactly as handed to the vendor, is now the vendor's to speak. The
        text is kept so the reply can be said again if the caller missed it (T-16)."""
        turn = self._turns.pop(turn_id, None)
        if turn is not None:
            self._due.append(turn)
            if text:
                self._said[turn_id] = _Said(text, turn.received)
                while len(self._said) > _SAID_REMEMBERED:
                    del self._said[next(iter(self._said))]
                if self.on_handed is not None:
                    self.on_handed(turn_id, text)

    def spoken(self, transcript: str) -> None:
        """The vendor finished a response of its own, saying ``transcript`` (T-17, #201, FR-055).
        If it is the first one since the latest reply was handed over, it is that reply's recorded
        spoken text: what a re-speak says, word for word. A later response (a re-speak's, the
        model's own talk) never replaces it."""
        if not transcript or not self._said:
            return
        said = self._said[next(reversed(self._said))]
        if not said.spoken:
            said.spoken = transcript

    def latest_unheard(self) -> tuple[str, str] | None:
        """``(turn id, text)`` of the latest reply handed to the vendor, if the caller did not hear
        it to the end; else ``None`` (T-16, FR-053). ``text`` is the reply's recorded spoken text,
        else what the brain handed over (T-17). Only the latest: an earlier unheard reply is
        never said once a later one has been."""
        if not self._said:
            return None
        turn_id = next(reversed(self._said))
        if turn_id not in self._replies.missed:
            return None
        said = self._said[turn_id]
        return turn_id, said.spoken or said.text

    def respeaking(self, turn_id: str) -> None:
        """``turn_id``'s reply is about to be said again (T-16): the first bot speech to start now
        carries it, and heard in full it counts as heard (FR-081)."""
        said = self._said.get(turn_id)
        if said is not None:
            self._due.append(_Handed(turn_id, said.received))

    def respeak_abandoned(self, turn_id: str) -> None:
        """A re-speak expected by :meth:`respeaking` will not play: no speech is owed for it."""
        for index in range(len(self._due) - 1, -1, -1):
            if self._due[index].turn_id == turn_id:
                del self._due[index]
                return

    def never_spoken(self, turn_id: str) -> None:
        """It ended without its reply reaching the vendor: cancelled, timed out or dropped."""
        turn = self._turns.pop(turn_id, None)
        if turn is not None:
            self._replies.settle(turn_id, received=turn.received, heard=0, completed=False)

    @property
    def awaiting_speech(self) -> bool:
        """A reply is handed to the vendor and its speech has not started (T-16)."""
        return bool(self._due)

    @property
    def stalled(self) -> bool:
        """The replies' speech stalled mid-play: nothing plays for now, but the rest is to come."""
        return self._stalled_at is not None

    def bot_started(self) -> None:
        if self._stalled_at is not None:
            # The rest of a stalled reply: its silence is not time it played.
            self._started_at += self.clock() - self._stalled_at
            self._stalled_at = None
            return
        if self._due and not self._playing:
            self._playing, self._due = self._due, []
            self._started_at = self.clock()

    def bot_stopped(self, *, stalled: bool = False) -> None:
        """The speech carrying the replies ended uncut: heard in full — unless the vendor is still
        generating it (``stalled``; class docstring)."""
        if stalled and self._playing:
            if self._stalled_at is None:
                self._stalled_at = self.clock()
            return
        self._stalled_at = None
        playing, self._playing = self._playing, []
        ended = self.clock()
        overlap = self._first_overlap(ended)
        if overlap is not None:
            # T-14 (FR-017, FR-042): speech that fell in a gap or an interruption was not heard,
            # whatever way it ended -- only what played before it counts.
            self._settle_cut(playing, overlap)
            return
        for turn in playing:
            self._replies.settle(
                turn.turn_id, received=turn.received, heard=turn.received, completed=True
            )
            if turn.received:
                self._settled.append(_Settled(turn.turn_id, turn.received, self._started_at, ended))
        horizon = ended - _SETTLED_REMEMBERED_SECONDS
        self._settled = [r for r in self._settled if r.ended > horizon][-_SETTLED_REMEMBERED:]

    def _first_overlap(self, until: float) -> float | None:
        if self.gaps is None:
            return None
        return self.gaps.first_overlap(self._started_at, until)

    def _settle_cut(self, playing: list[_Handed], played_until: float) -> None:
        """Settle ``playing`` as heard up to ``played_until``, and never in full."""
        budget = int(max(0.0, played_until - self._started_at) * self.chars_per_second)
        for turn in playing:
            heard = min(max(turn.received - 1, 0), budget)
            budget -= heard
            self._replies.settle(turn.turn_id, received=turn.received, heard=heard, completed=True)

    def response_done(self) -> None:
        """The vendor finished a response: replies stalled until now ended at the stall."""
        if self._stalled_at is not None:
            self.bot_stopped()

    def interrupted(self) -> None:
        """A press while the agent spoke, or in a stall's silence: the replies it carried were
        heard as far as it got."""
        playing, self._playing = self._playing, []
        played_until = self._stalled_at if self._stalled_at is not None else self.clock()
        self._stalled_at = None
        overlap = self._first_overlap(played_until)
        if overlap is not None:
            # T-14: nothing past a gap was heard, and a cut reply is never heard in full.
            self._settle_cut(playing, min(played_until, overlap))
            return
        budget = int((played_until - self._started_at) * self.chars_per_second)
        for turn in playing:
            heard = min(turn.received, budget)
            budget -= heard
            self._replies.settle(turn.turn_id, received=turn.received, heard=heard, completed=True)

    def reports(self) -> dict[str, int]:
        """``{turn id: characters heard}`` for each reply the caller did not hear to the end,
        consumed: send them with the next brain turn."""
        return self._replies.take()

    def restore(self, reports: Mapping[str, int]) -> None:
        self._replies.restore(reports)
