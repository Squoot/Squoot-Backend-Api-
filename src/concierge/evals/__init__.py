"""The concierge eval harness — runs the production graph against scripted conversations.

Package layout:

- ``runner.py`` (#50) — constructs the production graph (``build_graph``) over ``StubBackend`` and a
  scripted ``model_factory``, drives a multi-turn scripted conversation through it (including the
  confirm-gate interrupt/resume cycle), and records a structured :class:`~concierge.evals.trace.RunTrace`.
- ``trace.py`` (#50) — the typed trace object: per-turn tool calls, holds, commits, gate interrupts
  and their resolution, and the assistant's reply text.
- ``assertions.py`` (#51) — the structural assertion vocabulary evaluated against a ``RunTrace``:
  tool sequence (with A5 alternate-ordering groups), intent-argument subset match, hold-before-commit,
  commit-only-after-affirmative-resolution, no-commit-without-prior-hold, hold-survives-an-unclear-answer,
  and reply-content predicates. FR-003 lives here: no assertion kind is ever transcript equality.
- ``scenario.py`` (#51) — the on-disk scenario file format (JSON) + loader. Dropping a new file into
  ``scenarios/`` makes the harness pick it up with no code change (FR-017/SC-008).
- ``scenarios/`` (#51+) — committed scenario definitions; the eight golden scenarios (#52) live here.
- ``run.py`` / ``__main__.py`` (#53) — the run entrypoint: ``python -m concierge.evals
  --repetitions K [--scenario NAME]`` runs the golden set (or one named scenario) ``K`` times each
  against the graph's configured model and reports ``pass^k`` verdicts (FR-019/FR-020) plus a
  failure report (FR-012). ``--repetitions/-k`` has no default — an omitted flag is refused
  (FR-019/SC-011). Kept out of the default ``pytest -q`` gate and out of CI (FR-014): reached only
  via the explicit CLI invocation or by importing ``concierge.evals.run`` directly.

Nothing in ``src/concierge/api`` or ``src/concierge/transport`` imports this package — it is harness
tooling, not part of the shipped runtime path (INV-002: the harness adapts to the graph, never the
reverse).
"""

from __future__ import annotations
