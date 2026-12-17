"""``PhraseBag``: variety per draw, without ever repeating back to back.

The realtime service's wait and opening acks are dealt from it (``transport/realtime.py``).
"""

from __future__ import annotations

from concierge.transport.phrases import PhraseBag


def test_the_bag_deals_every_phrase_before_repeating_any() -> None:
    """The no-repeat guarantee, asserted at the level it is actually made.

    Picking independently at random would satisfy "the phrases vary" and still hand the caller the
    same sentence twice running roughly one draw in thirty — and a back-to-back repeat is the one
    thing that most makes a line sound like a recording. Dealing without replacement makes that
    impossible rather than merely unlikely, so that is what is tested.
    """
    bag = PhraseBag(("a", "b", "c"), seed=7)
    dealt = [bag.draw() for _ in range(3)]

    assert sorted(dealt) == ["a", "b", "c"], (
        f"three draws from a three-phrase bag must be the three phrases, got {dealt} — dealing "
        "with replacement is what lets an immediate repeat through"
    )


def test_a_reshuffle_cannot_repeat_the_phrase_that_just_ended_the_last_bag() -> None:
    """The boundary the no-repeat guarantee is easiest to lose at.

    Each bag individually contains no repeats, but a fresh shuffle may legally place the phrase
    that just ended the previous bag at the head of the next one — producing exactly the
    back-to-back repeat the class promises not to. Swept over many seeds because a single seed
    would pass by luck: the bad arrangement is only one of several a shuffle can produce.
    """
    for seed in range(200):
        bag = PhraseBag(("a", "b", "c"), seed=seed)
        dealt = [bag.draw() for _ in range(9)]  # three full bags
        adjacent = [(x, y) for x, y in zip(dealt, dealt[1:], strict=False) if x == y]
        assert not adjacent, (
            f"seed {seed} dealt {dealt} — the same phrase twice in a row across a bag boundary, "
            "which is the repeat the reshuffle swap exists to prevent"
        )


def test_a_single_phrase_bag_degrades_to_that_phrase_rather_than_refusing() -> None:
    """The no-repeat guarantee is unsatisfiable with one phrase; repeating beats saying nothing."""
    bag = PhraseBag(("only one.",), seed=1)

    assert [bag.draw() for _ in range(4)] == ["only one."] * 4


def test_an_empty_bag_deals_nothing_and_is_how_an_ack_is_turned_off() -> None:
    """An empty configured sequence is the documented off switch, not a degenerate case."""
    assert PhraseBag((), seed=1).draw() is None
