"""Typed decisions about text we have already produced.

A small, separate service that answers yes/no questions with a calibrated probability — a judge,
never an author. It generates no text, calls no tools, holds no identity, and decides nothing about
what a caller said; it reads output and reports a number.

Two properties make it safe to add:

- **It is additive.** Unconfigured, :func:`~concierge.decisions.client.build_client` returns a
  client that decides nothing, and every caller proceeds exactly as it does today. There is no
  configuration under which a caller takes a *different* path.
- **It cannot author.** The question vocabulary is a closed registry of static constants
  (:mod:`concierge.decisions.questions`); callers name a key and cannot build a question, so
  nothing assembled at runtime can travel out with one.

What it is deliberately NOT used for: deciding whether a caller consented. That judgement belongs
to ``brain/graph.py``'s ``classify_confirmation`` and to the structural confirm gate around it
(ADR-0008, ADR-0014) — an authorisation control whose conservatism is the encoded record of real
incidents, and which fails closed by construction. A calibrated probability is the wrong instrument
for it.
"""

from concierge.decisions.client import (
    DecisionClient,
    FakeClient,
    JevClient,
    NullClient,
    build_client,
)
from concierge.decisions.questions import QUESTIONS, NoulSpec, question_keys

__all__ = [
    "QUESTIONS",
    "DecisionClient",
    "FakeClient",
    "JevClient",
    "NoulSpec",
    "NullClient",
    "build_client",
    "question_keys",
]
