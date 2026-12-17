"""The vendor seam for the typed decision service.

**This module is the only place in ``src/`` that may import the vendor SDK.** That is not a
convention, it is asserted by ``tests/unit/test_decisions_egress.py``, because the failure this
guards against is a second call site added later on a path nobody re-audits. One import means one
place to check what leaves.

**``None`` is the contract.** Every failure — no key, no SDK installed, a timeout, a rate limit, a
transport error, a malformed or partial response — returns ``None`` from :meth:`decide`. No
exception escapes. ``None`` means "this service reached no decision", and every caller must then do
exactly what it would have done had this service never existed. That is what makes adding it
additive rather than a change: there is no configuration under which a caller takes a *different*
path, only one under which it takes *no extra* path.

A partial result is treated as no result. If any requested key is missing from the response the
whole call returns ``None``, rather than a dict a caller might index defensively and silently read
a default from — the shape of bug where a guard "didn't fail" because it was never reached.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Protocol, cast, runtime_checkable

from concierge.decisions.questions import NoulSpec

logger = logging.getLogger(__name__)

#: The vendor SDK's own logger. It emits the full request body — including the text being judged —
#: at DEBUG.
_VENDOR_LOGGER = "typesafe_sdk"


def _silence_vendor_request_logging() -> None:
    """Stop the vendor SDK logging the text we asked it to judge.

    Found by running the real client against a bad key and grepping the log stream, not by reading
    the code: at DEBUG the SDK logs the serialised request body, which contains the reply text
    verbatim. Our services run at INFO so this is latent rather than live, but `log_level` is a
    configurable setting and a debugging session is exactly when someone raises it — which is also
    exactly when the text would start landing in CloudWatch.

    Pinned at INFO rather than disabled outright, so genuine vendor warnings and errors still
    surface. This is the same failure shape as the Pipecat/loguru transcript leak: the controls we
    write cover the code we write, and a dependency's own logger is neither.
    """
    vendor = logging.getLogger(_VENDOR_LOGGER)
    if vendor.level < logging.INFO:
        vendor.setLevel(logging.INFO)


@runtime_checkable
class DecisionClient(Protocol):
    """Answers typed yes/no questions about a piece of text.

    Implementations never raise. See the module docstring for why ``None`` is the only failure
    signal.
    """

    async def decide(
        self, text: str, questions: Mapping[str, NoulSpec]
    ) -> Mapping[str, float] | None:
        """Probability (0-1) that the answer is *yes*, per question key, or ``None``."""
        ...


class NullClient:
    """Decides nothing, always.

    Selected whenever no API key is configured, which is the default everywhere. It exists so that
    "unconfigured" is a real object with the real interface rather than a ``None`` every call site
    has to remember to check — the check happens once, on the return value, which callers must
    handle anyway.
    """

    async def decide(
        self, text: str, questions: Mapping[str, NoulSpec]
    ) -> Mapping[str, float] | None:
        return None


class JevClient:
    """Calls TypeSafe's System One API, answering every question in ONE request.

    Batching is the point: the vendor answers a whole question set in a single round trip, so the
    cost of asking three questions is the cost of asking one. Callers should therefore collect
    every question they need and ask once, never loop.
    """

    def __init__(self, *, api_key: str, timeout_ms: int, model: str = "jev-latest") -> None:
        """Build a client bound to an explicit key.

        ``api_key`` is passed to the SDK explicitly and never left to its ambient environment read,
        so ``Settings`` stays the single source of truth for the credential even though the
        variable name is SDK-native and unprefixed. See ``Settings.typesafe_api_key``.

        The SDK is imported HERE, lazily, so that this module — and therefore ``NullClient`` and
        the protocol — import cleanly when the optional ``decisions`` extra is not installed.
        """
        from typesafe_sdk import AsyncTypeSafeClient, RetryPolicy  # noqa: PLC0415

        _silence_vendor_request_logging()
        self._model = model
        self._client = AsyncTypeSafeClient(
            api_key=api_key,
            retry=RetryPolicy(timeout=timeout_ms / 1000),
        )

    async def decide(
        self, text: str, questions: Mapping[str, NoulSpec]
    ) -> Mapping[str, float] | None:
        if not questions:
            return None

        try:
            from typesafe_sdk import Noul, NoulAnswer, NoulCriteria  # noqa: PLC0415

            asked = {
                key: Noul(
                    instructions=spec.instructions, criteria=cast(NoulCriteria, spec.criteria)
                )
                if spec.criteria
                else Noul(instructions=spec.instructions)
                for key, spec in questions.items()
            }
            result = await self._client.system_one(text, asked, model=self._model)

            # `.answers` is keyed by the names we asked under, and a Noul's `.noul` is the
            # probability that the answer is YES — the single number that describes a two-outcome
            # distribution completely, which is why a Noul carries no separate confidence field.
            #
            # The isinstance check is not ceremony: `answers` is typed as a union of Noul/Choice/
            # Score answers, so a response carrying an unexpected kind under one of our keys would
            # otherwise raise AttributeError here and be swallowed as "no verdict". Checking makes
            # that a deliberate `None` rather than an exception we happen to catch, and keeps this
            # honest if the question set ever grows a non-Noul member.
            answers: dict[str, float] = {}
            for key in questions:
                answer = result.answers.get(key)
                if not isinstance(answer, NoulAnswer):
                    return None
                answers[key] = float(answer.noul)
        except Exception:
            # Deliberately broad, and deliberately logging no text. Every failure mode of a network
            # call collapses to the same outcome here — the caller proceeds as if this service did
            # not exist — so distinguishing them at this boundary would buy nothing and risk
            # letting one escape. `exc_info` carries the type and stack; the judged text never
            # reaches the log, on any branch, including this one.
            logger.warning("decision service reached no verdict", exc_info=True)
            return None

        return answers

    async def aclose(self) -> None:
        """Release the underlying HTTP session. Never raises."""
        try:
            await self._client.aclose()
        except Exception:  # pragma: no cover - teardown must not fail a caller
            logger.debug("decision client close failed", exc_info=True)


class FakeClient:
    """A scripted client for tests. Never touches the network.

    ``raises`` exists so a test can prove the *fallback actually fires* rather than merely that the
    happy path produced a sensible-looking answer — a guard that never ran cannot be distinguished
    from a guard that passed, unless the failure is injected deliberately.
    """

    def __init__(
        self,
        answers: Mapping[str, float] | None = None,
        *,
        raises: BaseException | None = None,
    ) -> None:
        self._answers = answers
        self._raises = raises
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    async def decide(
        self, text: str, questions: Mapping[str, NoulSpec]
    ) -> Mapping[str, float] | None:
        self.calls.append((text, tuple(questions)))
        if self._raises is not None:
            # Mirrors JevClient: a failing vendor is a `None`, not an exception, at this boundary.
            logger.warning("decision service reached no verdict", exc_info=False)
            return None
        if self._answers is None:
            return None
        missing = set(questions) - set(self._answers)
        if missing:
            return None
        return {key: self._answers[key] for key in questions}


def build_client(*, api_key: str, timeout_ms: int, model: str = "jev-latest") -> DecisionClient:
    """The client for this configuration — :class:`NullClient` when unconfigured or unavailable.

    An absent key selects a client that decides nothing, and so does an absent SDK: neither is an
    error, because the whole point is that this service is additive. A deployment that has never
    heard of it behaves exactly as it does today.
    """
    if not api_key:
        return NullClient()
    try:
        return JevClient(api_key=api_key, timeout_ms=timeout_ms, model=model)
    except ImportError:
        logger.info(
            "typed decision service configured but its SDK is not installed "
            "(install the 'decisions' extra) — continuing without it"
        )
        return NullClient()
