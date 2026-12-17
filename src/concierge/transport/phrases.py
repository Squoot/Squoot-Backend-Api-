"""A no-repeat bag of spoken phrases.

The realtime service's wait and opening acks (``transport/realtime.py``) are each drawn from a
pool of interchangeable phrases, so the caller hears different wording each time and never the
same sentence twice running — one fixed phrase is what makes a line sound like a recording.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

__all__ = ["PhraseBag"]


class PhraseBag:
    """Deals phrases one at a time so the same one is never heard twice in a row.

    A shuffled bag, not an independent random pick per draw. Picking independently from thirty
    phrases gives roughly a 1-in-30 chance of an immediate back-to-back repeat on every draw — and
    a back-to-back repeat is the single thing that most makes a line sound like a recording, which
    is the whole failure a pool exists to avoid. Dealing without replacement makes that
    impossible by construction rather than merely unlikely: every phrase in the bag is spoken once
    before any is spoken again.

    Reshuffles when the bag empties, so it never runs dry on a long call. The reshuffle is where
    the guarantee is easiest to lose — a fresh shuffle can legally put the phrase that just ended
    the last bag at the head of the next one, which is exactly the back-to-back repeat this class
    promises not to produce. So the first phrase of a reshuffled bag is re-drawn if it matches the
    one just dealt (a single swap, not a reshuffle loop — with two or more phrases one swap always
    resolves it, and it cannot loop).

    Seeded per instance rather than using the module-level ``random`` functions, so two concurrent
    voice sessions each get their own sequence and neither can perturb the other's. Passing an
    explicit ``seed`` makes a bag fully reproducible, which is what lets the tests assert real
    sequences instead of merely asserting membership.

    A single-phrase bag degenerates cleanly to "always that phrase" — the no-repeat guarantee is
    unsatisfiable with one phrase, and refusing to deal would be worse than repeating. An empty
    bag deals ``None``, which is how an ack is disabled (an empty configured sequence), rather than
    a special case the caller has to test for.
    """

    __slots__ = ("_phrases", "_random", "_remaining", "_last")

    def __init__(self, phrases: Sequence[str], *, seed: int | None = None) -> None:
        self._phrases = tuple(phrases)
        self._random = random.Random(seed)
        self._remaining: list[str] = []
        self._last: str | None = None

    def draw(self) -> str | None:
        """Take the next phrase, or ``None`` when the bag is empty (the disabled case)."""
        if not self._phrases:
            return None
        if not self._remaining:
            self._remaining = list(self._phrases)
            self._random.shuffle(self._remaining)
            # Do not let a reshuffle undo the no-repeat guarantee across the bag boundary.
            if len(self._remaining) > 1 and self._remaining[-1] == self._last:
                self._remaining[-1], self._remaining[-2] = (
                    self._remaining[-2],
                    self._remaining[-1],
                )
        phrase = self._remaining.pop()
        self._last = phrase
        return phrase
