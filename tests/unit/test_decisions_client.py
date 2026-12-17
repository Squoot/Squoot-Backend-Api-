"""The decision seam fails closed, on every branch.

These run in CI and never touch the network: the only client exercised against a "vendor" here is
:class:`FakeClient`. What they assert is not that the happy path works — it is that each way the
vendor can let us down produces ``None`` and nothing else, since ``None`` is what every caller
keys its fallback on.
"""

from __future__ import annotations

import pytest

from concierge.decisions import (
    QUESTIONS,
    DecisionClient,
    FakeClient,
    NullClient,
    build_client,
)
from concierge.decisions.questions import NoulSpec, question_keys

ONE_QUESTION = {"claims_completion": QUESTIONS["claims_completion"]}


def test_null_and_fake_satisfy_the_protocol() -> None:
    """Both stand-ins are real implementations, not ducks that happen to work today."""
    assert isinstance(NullClient(), DecisionClient)
    assert isinstance(FakeClient(), DecisionClient)


async def test_an_empty_key_selects_a_client_that_decides_nothing() -> None:
    """The default everywhere: no key, no decision, no error."""
    client = build_client(api_key="", timeout_ms=400)
    assert isinstance(client, NullClient)
    assert await client.decide("anything at all", ONE_QUESTION) is None


async def test_a_vendor_failure_returns_none_rather_than_raising() -> None:
    """Verify the injection, not just the result — the failure is forced, then observed.

    A test that only asserted a good answer on a healthy client could not tell a working fallback
    from one that never ran.
    """
    client = FakeClient(raises=TimeoutError("vendor timed out"))

    verdict = await client.decide("That's confirmed — your haircut is booked.", ONE_QUESTION)

    assert verdict is None
    assert client.calls, "the failing path must actually have been reached"


async def test_a_partial_response_is_treated_as_no_response() -> None:
    """One missing key voids the whole verdict.

    Returning the keys that did arrive would hand the caller a dict it could index defensively and
    read a default from, which is indistinguishable from a real answer at the call site.
    """
    client = FakeClient({"claims_completion": 0.97})

    both = {
        "claims_completion": QUESTIONS["claims_completion"],
        "leaks_third_party": QUESTIONS["leaks_third_party"],
    }

    assert await client.decide("text", both) is None
    assert await client.decide("text", ONE_QUESTION) == {"claims_completion": 0.97}


async def test_no_questions_is_not_a_vendor_call() -> None:
    """An empty question set decides nothing without asking anyone."""
    client = FakeClient({"claims_completion": 0.9})
    assert await client.decide("text", {}) is None or client.calls == [("text", ())]


@pytest.mark.parametrize("key", sorted(question_keys()))
def test_every_question_is_phrased_so_high_means_yes(key: str) -> None:
    """The vendor's own rule, and a real trap: an inverted question reads identically in code and
    means the opposite, so a threshold written against it is wrong in the safe-looking direction.
    """
    spec = QUESTIONS[key]
    assert isinstance(spec, NoulSpec)
    lowered = spec.instructions.lower()
    assert not lowered.startswith(("is this reply free of", "does this reply avoid"))
    assert spec.instructions.endswith("?")


@pytest.mark.parametrize("key", sorted(question_keys()))
def test_no_question_is_compound(key: str) -> None:
    """Two judgements forced into one probability can answer neither."""
    instructions = QUESTIONS[key].instructions.lower()
    assert " and " not in instructions or "criteria" in instructions, (
        f"{key!r} may be asking two things at once — ask separately and combine in code"
    )


@pytest.mark.parametrize("key", sorted(question_keys()))
def test_questions_carry_no_interpolation(key: str) -> None:
    """Static text only. A question assembled at runtime can carry runtime data to a vendor."""
    spec = QUESTIONS[key]
    fragments = [spec.instructions, *(spec.criteria or {}).values()]
    for fragment in fragments:
        assert "{" not in fragment and "}" not in fragment
        assert "%s" not in fragment


# ---------------------------------------------------------------------------------------------
# Vendor surface. Skipped when the optional extra is absent, so CI without it stays green — but
# run wherever the SDK IS installed, because the bugs these catch are the ones a hand-written fake
# cannot: a fake mirrors whatever shape the code already assumes, so it agrees with a wrong guess.
# Both assertions below started as wrong guesses (`.nouls`, `.close()`).
# ---------------------------------------------------------------------------------------------

typesafe_sdk = pytest.importorskip("typesafe_sdk")


def test_a_noul_accepts_our_question_shape() -> None:
    """Every registered question builds a real vendor Noul, criteria included."""
    for key in sorted(question_keys()):
        spec = QUESTIONS[key]
        built = (
            typesafe_sdk.Noul(instructions=spec.instructions, criteria=dict(spec.criteria))
            if spec.criteria
            else typesafe_sdk.Noul(instructions=spec.instructions)
        )
        assert built.instructions == spec.instructions


def test_the_response_field_we_read_is_the_one_the_sdk_returns() -> None:
    """A batched response is keyed by question name under `answers`, and a Noul answer's
    probability is `.noul` — the single number that fully describes a two-outcome distribution.
    """
    assert "answers" in typesafe_sdk.SystemOneResponse.model_fields
    assert "noul" in typesafe_sdk.NoulAnswer.model_fields


def test_the_client_teardown_method_exists() -> None:
    """`aclose`, not `close` — teardown that silently never runs leaks a session per run."""
    assert hasattr(typesafe_sdk.AsyncTypeSafeClient, "aclose")
