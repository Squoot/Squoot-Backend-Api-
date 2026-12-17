"""The call flow — every step of a voice call, provable in order from the logs.

A step is one :meth:`ConversationRecorder.flow` call: an application log line on the
``concierge.call_flow`` logger (ids, counts and enums only) and, with the conversation log on, the
same step as a full record in its group. Both carry the call's id — the voice stage's connection
id, sent to the brain as ``X-Call-Id`` — and a per-call ``seq``; the brain's also carry the
``turn_id`` the voice stage sent as ``X-Turn-Id``. ``docs/ARCHITECTURE.md`` §5 has the Logs Insights
queries that put one call back together across both services.

The catalog, by service:

* **voice** — ``session_start`` (lease_id, pipeline) · ``session_end`` (reason, media_connected,
  caller_hung_up, restarts) · ``press`` (bot_speaking) · ``barge_in`` (played_ms) · ``release`` (held_ms,
  audio_ms, committed) · ``cancel`` (bot_speaking) · ``bot_speech_start`` · ``bot_speech_end``
  (played_ms, interrupted) · ``caller_audio`` (audio_ms, level_dbfs, peak_dbfs, voiced_pct) — how
  loud a released hold was, never the audio · ``caller_transcript`` (chars, word_count, late, stale) ·
  ``caller_transcript_failed`` (stale, reason: ``empty`` | ``punctuation`` | ``prompt_echo`` |
  ``vendor_failed``) · ``gate_asked`` (new_gate, states_action) ·
  ``gate_question_stalled`` · ``gate_question_cut`` · ``gate_heard_in_full`` ·
  ``restate_waived`` (reason) · ``caller_hold_expired`` (held_ms) · ``gate_answer`` (outcome,
  previous_turn_interrupted, waited_ms, paraphrased) · ``tool_start`` / ``tool_end`` (tool, tool_call_id; duration_ms, outcome) ·
  ``brain_turn_start`` / ``brain_turn_end`` (turn_id, tool_call_id, kind,
  previous_turn_interrupted, delegated, caller_words, caller_words_chars; outcome, duration_ms,
  gate_asked, hangup) · ``reply_played``
  (turn_id, received_chars, heard_chars, completed) — how much of a brain turn's reply the caller
  heard (``transport/heard.py``) · ``reply_unheard`` (turn_id, received_chars, heard_chars) — a
  reply that settled as heard, taken back when a gap opened behind it · ``gate_question_unheard``
  (when: ``during`` | ``after``) — the gate's question played in, or into, a gap or an audio
  interruption (T-14) · ``media_state`` (state, stack_state, since_first_offer_ms) — one
  step per change of the call's media condition · ``restart_accepted`` (attempt, answer_ms) ·
  ``media_restored`` (gap_ms) — from the last sign of life before the media went down ·
  ``media_route`` (route_type) — host, srflx, prflx, relay or unknown; never an address ·
  ``confirm_card_sent`` (new_gate) — the armed hold's confirmation card sent to the app ·
  ``confirm_card_shown`` (current) — the app reports the card on its screen · ``confirm_card_cleared``
  (reason) — the app told to take it down · ``card_tap`` (outcome: ``submitted`` | ``ignored``,
  reason, confirmed) — a tap on it (``transport/confirm_card.py``) · ``chat_boundary`` (kind:
  ``open`` | ``close``, outcome: ``pending`` | ``current`` | ``malformed``) — the app's
  ``chat_open``/``chat_close`` · ``conversation_switched`` (named, messages) — a press moved the
  line to another conversation · ``conversation_started`` — the line told the app the conversation
  it started (``transport/line_conversation.py``) · ``text_turn`` (kind, outcome, new_conversation,
  resume, chars) / ``text_turn_end`` (outcome, duration_ms, gate_asked) — a typed message on the
  text channel and its streamed answer (``textline/``, channel ``text``).
* **agents** — ``turn_start`` (modality, kind, previous_turn_interrupted, voice_greeted,
  delegated, caller_words, caller_words_chars) /
  ``turn_end`` (outcome, duration_ms, gate_armed, hangup; trace_id — the turn's Langfuse trace,
  with tracing on) · ``session_end`` (gate_armed) ·
  ``gate_restated`` (reason, hold_id, restates) — ``restates`` counts this hold's
  re-statements over a barge-in · ``gate_restate_capped`` (hold_id, restates) — a barge-in over a
  question already re-stated once, whose words are read this time · ``confirm_stale`` (hold_id,
  armed) — a tap naming a hold
  that is not the armed one, answering nothing ·
  ``gate_verdict`` (verdict, via, hold_id, reason, words_chars) — ``reason`` names the rule
  that decided it (``api/call_flow.py``), ``words_chars`` the answer's length, never its words ·
  ``hold_declined`` (hold_id) · ``tool_start`` /
  ``tool_end`` (tool, tool_call_id; duration_ms, outcome) · ``schedule_check`` (mode, verdict) ·
  ``hold_proposed`` (hold_id, action, tool_call_id) · ``gate_asked`` (hold_id, reask) ·
  ``hold_committed`` (hold_id, status) · ``hold_outcome_unknown`` (hold_id) ·
  ``hold_commit_refused`` (hold_id, reason, code) · ``hold_released`` (hold_id, ok) · ``reply_spoken``
  (generated_chars, spoken_chars; words: text, generated) — the reply kept as said, against what
  the model wrote · ``reply_heard`` (reply_turn_id, spoken_chars, heard_chars; words: text,
  unheard) — that reply cut to what the caller heard (``api/heard.py``).

No step's application log line carries words: a count of characters, never the characters. The
conversation log's copy of the two reply steps carries them (``ConversationRecorder.flow``'s
``words``), as its ``assistant_turn`` does. The voice stage never names a
hold — the brain's steps do, as its application log already did.

The brain's capabilities report their own steps (a schedule check's verdict, a commit's outcome)
through :func:`call_flow_event`, which writes to whatever recorder the turn bound with
:func:`bind_call_flow` — so a capability names what happened without being handed a logger, and
does nothing outside a turn.
"""

from __future__ import annotations

import itertools
import threading
from collections import OrderedDict
from collections.abc import Iterator
from contextvars import ContextVar, Token
from typing import Any

from concierge.observability import trace_hold_outcome
from concierge.observability.conversation_log import FLOW_VALUE, ConversationRecorder

__all__ = [
    "CALL_FLOW_EVENTS",
    "bind_call_flow",
    "call_flow_event",
    "call_sequence",
    "flow_id",
    "release_call_flow",
]

CALL_FLOW_EVENTS = frozenset(
    {
        # voice
        "session_start",
        "press",
        "barge_in",
        "release",
        "cancel",
        "press_cut",
        "bot_speech_start",
        "bot_speech_end",
        "caller_audio",
        "caller_transcript",
        "caller_transcript_failed",
        "gate_question_stalled",
        "gate_question_cut",
        "gate_heard_in_full",
        "restate_waived",
        "caller_hold_expired",
        "gate_answer",
        "brain_turn_start",
        "brain_turn_end",
        "reply_played",
        "reply_unheard",
        "reply_respoken",
        "gate_question_unheard",
        "media_state",
        "restart_accepted",
        "media_restored",
        "media_route",
        "confirm_card_sent",
        "confirm_card_shown",
        "confirm_card_cleared",
        "card_tap",
        "chat_boundary",
        "conversation_switched",
        "conversation_started",
        "text_turn",
        "text_turn_end",
        # both
        "session_end",
        "restart_refused",
        "client_metrics",
        "gate_asked",
        "tool_start",
        "tool_end",
        # agents
        "turn_start",
        "turn_end",
        "gate_restated",
        "gate_restate_capped",
        "confirm_stale",
        "gate_verdict",
        "hold_declined",
        "schedule_check",
        "hold_proposed",
        "hold_committed",
        "hold_outcome_unknown",
        "hold_commit_refused",
        "hold_released",
        "reply_spoken",
        "reply_heard",
    }
)

_current: ContextVar[ConversationRecorder | None] = ContextVar("call_flow", default=None)


def flow_id(value: str | None) -> str | None:
    """A client-sent call or turn id, or ``None`` when it is missing or not shaped like an id — a
    header is caller-controlled, and what is not an id is never logged."""
    if value is None:
        return None
    value = value.strip()
    return value if FLOW_VALUE.fullmatch(value) else None


def bind_call_flow(recorder: ConversationRecorder) -> Token[ConversationRecorder | None]:
    """Make ``recorder`` the one :func:`call_flow_event` writes to, for this turn's context."""
    return _current.set(recorder)


def release_call_flow(token: Token[ConversationRecorder | None]) -> None:
    try:
        _current.reset(token)
    except ValueError:
        # Reset from another context (an async generator closed elsewhere): the binding dies with
        # the context it was made in anyway.
        pass


def call_flow_event(event: str, **fields: Any) -> None:
    """Record one step on the bound turn's recorder; nothing outside a turn. Never raises.

    A step that settles a hold (committed, released, refused, outcome unknown) is also recorded in
    the Langfuse trace of the run that settled it, as a ``hold_outcome`` event
    (:func:`~concierge.observability.trace_hold_outcome`) — with or without a recorder bound, and
    not at all with tracing off.
    """
    trace_hold_outcome(event, fields)
    recorder = _current.get()
    if recorder is not None:
        recorder.flow(event, **fields)


_SEQUENCES_REMEMBERED = 1024
_sequences: OrderedDict[str, Iterator[int]] = OrderedDict()
_sequences_lock = threading.Lock()


def call_sequence(call_id: str) -> Iterator[int]:
    """One count per call, shared by every turn this process serves for it, so a call's records
    number up across its turns. A call this task has not seen lately starts again at 1."""
    with _sequences_lock:
        sequence = _sequences.get(call_id)
        if sequence is None:
            sequence = _sequences[call_id] = _LockedCount()
            if len(_sequences) > _SEQUENCES_REMEMBERED:
                _sequences.popitem(last=False)
        else:
            _sequences.move_to_end(call_id)
        return sequence


class _LockedCount(Iterator[int]):
    def __init__(self) -> None:
        self._count = itertools.count(1)
        self._lock = threading.Lock()

    def __next__(self) -> int:
        with self._lock:
            return next(self._count)
