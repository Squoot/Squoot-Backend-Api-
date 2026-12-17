"""Runtime guard: no vendor-boundary handle ever reaches a caller (#158).

**The incident.** Live eval, 2026-10-07: the assistant said "Your booking reference is
h_b8f39a7322916f0d50d2c16c." A handle (``tools/handles.py``: ``h_`` + hex) is an opaque token for
the MODEL's use; a caller must never be shown or read one. Decision: the booking reference is
never spoken. fc2940f removed handles from the commit message and added a prompt rule and an eval
assertion, but a prompt cannot guarantee anything, and reads (``my_bookings``, search,
availability) still hand the model handles it can parrot.

**What this is.** A last-line filter on CALLER-FACING text only, applied where ``POST /v1/chat``
emits assistant words (``token`` events) and the confirm payload's prose fields (``summary``,
``assistant_reply``, ``clarification_needed``). Voice speaks only what arrives through that SSE
stream (``bridge`` tokens and the ``confirm`` payload), so this one point covers text and voice.
It deliberately does NOT touch tool results going to the model or stored state: the model needs
the handles to work, and rewriting them would break resolution.

A handle is replaced with the neutral words "your booking". Chunk boundaries are handled by
:class:`HandleScrubber`: a trailing run that could be the start of a handle is held back until the
next chunk or :meth:`HandleScrubber.flush`, so a handle split across stream chunks is still caught
and nothing is lost or reordered.

Each scrub is logged once per message as a structured ``handle_scrubbed`` event carrying a count
and the thread id — never the handle or any surrounding text.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

REPLACEMENT = "your booking"

# ``h_`` + hex. Real handles are 24 hex chars; 8+ is accepted to be safe.
_HANDLE = re.compile(r"\bh_[0-9a-f]{8,}\b")
# A trailing run that could still grow into a handle: ``h``, ``h_`` or ``h_`` + hex. The word
# boundary before it is checked separately (it may sit in the previous chunk).
_TAIL = re.compile(r"h(?:_[0-9a-f]{0,63})?\Z")
_WORD = re.compile(r"[A-Za-z0-9_]")

_PAYLOAD_PROSE_FIELDS = ("summary", "assistant_reply", "clarification_needed")


def scrub_text(text: str) -> tuple[str, int]:
    """Stateless form: replace every complete handle in ``text``; return (text, count)."""
    return _HANDLE.subn(REPLACEMENT, text)


class HandleScrubber:
    """Per-stream scrubber. ``feed`` each chunk, ``flush`` at end of the message."""

    def __init__(self) -> None:
        self._held = ""
        self._last = ""  # last character already emitted (word-boundary context)
        self.count = 0

    def _split(self, buf: str) -> int:
        """Index where a possible handle prefix begins at the end of ``buf``, else len(buf)."""
        m = _TAIL.search(buf)
        if m is None:
            return len(buf)
        before = buf[m.start() - 1] if m.start() > 0 else self._last
        if before and _WORD.fullmatch(before):
            return len(buf)  # mid-word: not a handle start
        return m.start()

    def _emit(self, text: str) -> str:
        out, n = scrub_text(text)
        self.count += n
        if out:
            self._last = out[-1]
        return out

    def feed(self, chunk: str) -> str:
        buf = self._held + chunk
        cut = self._split(buf)
        self._held = buf[cut:]
        return self._emit(buf[:cut])

    def flush(self) -> str:
        held, self._held = self._held, ""
        return self._emit(held)


def scrub_reply(text: str, thread: str) -> str:
    """Scrub one whole caller-facing message; log once if anything was replaced."""
    scrubber = HandleScrubber()
    out = scrubber.feed(text) + scrubber.flush()
    _log(scrubber.count, thread)
    return out


def scrub_payload(payload: Any, thread: str) -> Any:
    """Scrub the prose fields of a confirm payload; every other field is left untouched."""
    if not isinstance(payload, dict):
        return payload
    cleaned = dict(payload)
    total = 0
    for key in _PAYLOAD_PROSE_FIELDS:
        value = cleaned.get(key)
        if isinstance(value, str):
            cleaned[key], n = scrub_text(value)
            total += n
    _log(total, thread)
    return cleaned


def _log(count: int, thread: str) -> None:
    if count:
        logger.warning("handle_scrubbed", extra={"count": count, "thread_id": thread})
