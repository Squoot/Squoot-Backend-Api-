"""Exactly one module may talk to the decision vendor, and it may not log what it judged.

Audited mechanically rather than by review, because the failure this guards against is a *second*
call site added months from now on a path whose reviewer had no reason to think about egress. A
per-change review cannot see that; a test that walks the whole tree can.

The same reasoning applies to the log line on the failure branch. An `except` that logs the text it
was judging is a leak that only fires when something is already going wrong, which is exactly when
nobody is reading the diff.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "concierge"

#: The one module allowed to import the vendor SDK.
VENDOR_SEAM = SRC / "decisions" / "client.py"

VENDOR_MODULE = "typesafe_sdk"


def _python_files() -> list[Path]:
    return sorted(p for p in SRC.rglob("*.py") if "__pycache__" not in p.parts)


def _imports_vendor(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] == VENDOR_MODULE for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] == VENDOR_MODULE:
                return True
    return False


def test_only_the_seam_imports_the_vendor_sdk() -> None:
    """One import means one place to check what leaves."""
    importers = [p for p in _python_files() if _imports_vendor(p)]

    assert importers == [VENDOR_SEAM], (
        "the decision vendor SDK must be imported in exactly one module "
        f"({VENDOR_SEAM.relative_to(SRC)}), but found: "
        f"{[str(p.relative_to(SRC)) for p in importers]}"
    )


def test_the_detector_would_notice_a_second_importer(tmp_path: Path) -> None:
    """Proves this is a real detector rather than a check that always passes.

    Runs the same predicate the test above uses against a throwaway file, never against the
    repository's own tree.
    """
    leaky = tmp_path / "leaky.py"
    leaky.write_text("from typesafe_sdk import AsyncTypeSafeClient\n", encoding="utf-8")
    clean = tmp_path / "clean.py"
    clean.write_text("import logging\n", encoding="utf-8")

    assert _imports_vendor(leaky) is True
    assert _imports_vendor(clean) is False


def _judged_text_parameter_names() -> frozenset[str]:
    """The parameters carrying text we were asked to judge."""
    return frozenset({"text"})


@pytest.mark.parametrize("handler_name", ["decide"])
def test_the_failure_branch_never_logs_the_judged_text(handler_name: str) -> None:
    """A vendor failure logs the exception, never the content.

    Mirrors the shape already used for the side-reply handler in ``brain/graph.py``: identifiers
    and ``exc_info`` are fine, the text is not.
    """
    tree = ast.parse(VENDOR_SEAM.read_text(encoding="utf-8"), filename=str(VENDOR_SEAM))
    judged = _judged_text_parameter_names()

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute):
            continue
        if not (isinstance(func.value, ast.Name) and func.value.id == "logger"):
            continue

        for argument in [*node.args, *(kw.value for kw in node.keywords)]:
            names = {n.id for n in ast.walk(argument) if isinstance(n, ast.Name)}
            assert not (names & judged), (
                f"a logger call in {VENDOR_SEAM.name} references {names & judged} — "
                "the text being judged must never reach the logs, including on the failure branch"
            )


def test_the_seam_does_not_import_identity_or_brain_modules() -> None:
    """Nothing about who is calling travels with a decision request.

    The service judges text and needs no principal, no thread, and no hold to do it — so it must
    not be able to reach one by accident.
    """
    tree = ast.parse(VENDOR_SEAM.read_text(encoding="utf-8"), filename=str(VENDOR_SEAM))
    forbidden = {"concierge.brain", "concierge.tools", "concierge.transport"}

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert not any(module.startswith(f) for f in forbidden), (
                f"{VENDOR_SEAM.name} imports {module!r}; the decision seam must stay independent "
                "of identity, tools, and the brain"
            )


def test_the_vendor_sdks_own_logger_cannot_emit_the_judged_text() -> None:
    """A dependency's logger is not covered by the controls we write for our own code.

    Found by RUNNING the real client against a bad key and grepping the log stream: at DEBUG the
    vendor SDK logs the serialised request body, which carries the judged text verbatim. Our
    services run at INFO so it was latent — but `log_level` is configurable, and a debugging
    session is precisely when someone raises it and the text starts reaching CloudWatch.

    Asserts the *observable* property (nothing containing the text is emitted) rather than the
    implementation (a particular logger level), so a future SDK that leaks through a differently
    named logger still fails this.
    """
    pytest.importorskip("typesafe_sdk")

    import asyncio
    import io
    import logging

    from concierge.decisions import QUESTIONS, build_client

    marker = "ZZ-CANARY-UTTERANCE-ZZ"
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    root = logging.getLogger()
    previous_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    try:
        client = build_client(api_key="sk-deliberately-invalid", timeout_ms=400)

        async def _drive() -> None:
            # A 401 is expected and is the point: the failure path is where a body gets logged.
            assert await client.decide(marker, QUESTIONS) is None
            await client.aclose()

        asyncio.run(_drive())
    finally:
        root.removeHandler(handler)
        root.setLevel(previous_level)

    assert marker not in stream.getvalue(), (
        "the text being judged reached the logs via the vendor SDK's own logger"
    )
