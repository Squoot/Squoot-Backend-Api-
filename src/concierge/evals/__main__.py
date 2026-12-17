"""Entrypoint for ``python -m concierge.evals`` (#53) — see ``run.py`` for the documented
invocation and the ``pass^k`` semantics this executes.

Kept deliberately out of the default ``uv run pytest -q`` gate and out of CI (FR-014): this module
is reached only via the explicit ``python -m`` invocation below, never imported by any test that
runs under the default suite.
"""

from __future__ import annotations

import sys

from concierge.evals.run import main

if __name__ == "__main__":
    sys.exit(main())
