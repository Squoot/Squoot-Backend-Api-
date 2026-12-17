"""What the relay gateway tells the brain about a voice turn (voice-gateway-relay-only D0).

The gateway sends facts and judges nothing; every decision on them is the brain's, in code
(ADR-0008). This module reads the facts:

* ``X-Previous-Reply-Cut: played_ms=<int>;total_ms=<int>`` — the caller pressed talk while the
  previous reply played, after ``played_ms`` of the ``total_ms`` of audio the gateway had for it
  (``total_ms`` 0 when unknown). :func:`reply_unheard` judges it.
* ``X-Transcription-Failed: true`` — nothing was heard: the turn's message is empty and answers
  nothing, an armed gate included. The brain asks the caller to say it again in the model's own
  words (``concierge.brain.repeat_ask``); :func:`ask_to_repeat_sentence` is only the fallback.
"""

from __future__ import annotations

from dataclasses import dataclass

REPLY_HEARD_FRACTION = 0.9
"""How much of a reply must have played for it to count as heard. At or above it, a press over the
reply's tail does not make the brain say it again; below it, or with no known total, it does."""


@dataclass(frozen=True)
class ReplyCut:
    """A press over the previous reply: ms of its audio played, and ms the gateway had of it."""

    played_ms: int
    total_ms: int


def parse_reply_cut(raw: str | None) -> ReplyCut | None:
    """The cut fact in ``X-Previous-Reply-Cut``, or ``None`` when the header is absent.

    A header that is there but unreadable is still a press: it reads as nothing played of an
    unknown total, which :func:`reply_unheard` treats as not heard: the cautious reading. The
    header is client-asserted and unsigned, so it pushes both ways: a claim that the reply was
    heard lets a bare "yes" proceed where it would be restated (``api._is_clear_yes``), and a
    claim that it was not only makes the brain say more. What it can never do is commit: a hold
    still needs the readback and a yes the graph's ``confirm`` reads.
    """
    if raw is None:
        return None
    fields: dict[str, int] = {}
    for part in raw.split(";"):
        name, sep, value = part.partition("=")
        name, value = name.strip(), value.strip()
        if sep and value.isascii() and value.isdigit():
            fields[name] = int(value)
    played, total = fields.get("played_ms"), fields.get("total_ms")
    if played is None or total is None:
        return ReplyCut(0, 0)
    return ReplyCut(played, total)


def reply_unheard(cut: ReplyCut, *, threshold: float = REPLY_HEARD_FRACTION) -> bool:
    """Whether the cut reply played too little to count as heard: under ``threshold`` of its audio,
    or no known total to judge by."""
    if cut.total_ms <= 0:
        return True
    return cut.played_ms / cut.total_ms < threshold


def ask_to_repeat_sentence() -> str:
    """The fallback line for a turn nothing was heard on, said only when the model's own ask could
    not be had (its call failed or timed out). One ask; it answers and resolves nothing."""
    return "Sorry, I didn't catch that. Could you say it again?"
