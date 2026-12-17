"""INV-007/SC-006 (`realtime-voice-front` #101, T-036/T-052): ``brain/`` and ``tools/`` are
unmodified by this feature, proved by diff — not by a human reading one before commit.

The spec (``docs/adr/0014-realtime-fast-agent-front.md`` and this repo's whole ADR-0012 lineage)
treats this boundary as load-bearing: the realtime fast agent is *distinguished from*, not a
*reversal of*, the identity/tool-catalog rules the brain enforces, and that claim is only true if
``brain/`` and ``tools/`` genuinely never changed under this feature's branch. A spec note or a
reviewer's read of ``git diff`` is not mechanical enforcement — this module is.

Also folds in T-050 (SC-003): ``tests/unit/test_gate.py`` — the file that proves the confirm gate's
correctness — must be unmodified by this feature too, and green (asserted by the suite running it,
unmodified, elsewhere; this module only asserts it was never edited).

**Skip, never lie.** When the git binary is missing, this is not a git worktree, or no merge base
against ``origin/main`` can be resolved (e.g. a shallow single-branch checkout with no ``origin/main``
ref fetched), the test SKIPS rather than reporting a false pass — asserting "clean" from a diff that
never actually ran would be exactly the silent-pass failure mode this test exists to prevent. Every
skip path is narrow and specific (missing binary, non-git dir, unresolvable ref) — a git command that
runs and reports a real diff is never treated as a reason to skip.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_GUARDED_PATHS = ("src/concierge/brain", "src/concierge/tools")
_GATE_TEST_PATH = "tests/unit/test_gate.py"

# INV-007 is a property of `realtime-voice-front`'s OWN commits, not a permanent freeze on
# `brain/` and `tools/`. The spec words it that way — "unmodified **by this feature**"
# (`_spec/features/realtime-voice-front/specification.md:121`) — and the scope note is explicit
# that the boundary describes what THIS feature did.
#
# This guard used to diff against a live `origin/main` merge base, which asserts a property of
# whatever branch it happens to run on. That is strictly stronger than the invariant: it makes
# every LATER feature's legitimate change under `brain/` or `tools/` fail a test belonging to a
# feature that shipped before it. `concierge-real-backend-access` (#103) is exactly that case —
# its entire purpose is to put a real backend client into `tools/`, so it could never go green.
#
# Pinned to the feature's own range, the assertion is the one the spec actually makes, it still
# fires as a real detector (it is proved against the real commits below, not a tautology), and it
# is immune to later work. `_RANGE_BASE` is the commit before the feature's squash merge and
# `_RANGE_HEAD` is that merge itself (#102).
_RANGE_BASE = "f867e0d"
_RANGE_HEAD = "b3dfbbf"


def _git_available() -> bool:
    return shutil.which("git") is not None


def _run_git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
        cwd=REPO_ROOT,
    )


def _resolve_range() -> tuple[str, str] | None:
    """``realtime-voice-front``'s own commit range, or ``None`` when it cannot be resolved.

    Every ``None`` here is a skip, never a false "clean" (see module docstring). A shallow or
    partial clone may not contain these commits at all, which is a reason to skip, not to pass.
    """
    if not _git_available():
        return None
    try:
        inside = _run_git("rev-parse", "--is-inside-work-tree")
    except (OSError, subprocess.SubprocessError):
        return None
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        return None
    resolved: list[str] = []
    for ref in (_RANGE_BASE, _RANGE_HEAD):
        try:
            # ``^{commit}`` fails on anything that is not a real commit object present locally.
            rev = _run_git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
        except (OSError, subprocess.SubprocessError):
            return None
        if rev.returncode != 0 or not rev.stdout.strip():
            return None
        resolved.append(rev.stdout.strip())
    return resolved[0], resolved[1]


def _diff_paths(base: str, head: str, *paths: str) -> list[str]:
    """Files changed between ``base`` and ``head``, restricted to ``paths``.

    Both endpoints are fixed commits, so this reports what ``realtime-voice-front`` itself changed
    and nothing else. It no longer spans the working tree: a later feature's edit to ``tools/`` is
    that feature's business, and folding it in here is precisely the defect this replaced.
    """
    result = _run_git("diff", "--name-only", base, head, "--", *paths)
    assert result.returncode == 0, (
        f"git diff failed unexpectedly (rc={result.returncode}): {result.stderr}"
    )
    return [line for line in result.stdout.splitlines() if line.strip()]


def test_brain_and_tools_are_unmodified_by_realtime_voice_front() -> None:
    """INV-007/SC-006/T-036/T-052: ``realtime-voice-front``'s own commits touch no file under
    ``src/concierge/brain/`` or ``src/concierge/tools/``.
    """
    commit_range = _resolve_range()
    if commit_range is None:
        pytest.skip(
            f"cannot resolve realtime-voice-front's commit range {_RANGE_BASE}..{_RANGE_HEAD} "
            "(no git, not a work tree, or a shallow clone without those commits) — skipping "
            "rather than asserting a diff that never ran"
        )

    base, head = commit_range
    changed = _diff_paths(base, head, *_GUARDED_PATHS)

    assert changed == [], (
        "INV-007 violated: realtime-voice-front (#102) must not modify brain/ or tools/, but its "
        f"own diff {_RANGE_BASE}..{_RANGE_HEAD} shows changes under {_GUARDED_PATHS!r}: {changed!r}"
    )


def test_test_gate_is_unmodified_by_realtime_voice_front() -> None:
    """T-050 (SC-003): ``tests/unit/test_gate.py`` itself is untouched by ``realtime-voice-front``
    — the gate's correctness is proved by the SAME 20 tests that existed before that feature, run
    unmodified, not by a rewritten test suite that could quietly loosen what it checks.

    Pinned to that feature's own commit range for the same reason as the test above: a later
    feature that legitimately edits the gate's tests is not a violation of *this* invariant.
    """
    commit_range = _resolve_range()
    if commit_range is None:
        pytest.skip(
            f"cannot resolve realtime-voice-front's commit range {_RANGE_BASE}..{_RANGE_HEAD} "
            "(no git, not a work tree, or a shallow clone without those commits) — skipping "
            "rather than asserting a diff that never ran"
        )

    base, head = commit_range
    changed = _diff_paths(base, head, _GATE_TEST_PATH)

    assert changed == [], (
        f"{_GATE_TEST_PATH} must stay unmodified by realtime-voice-front (#102, SC-003), but its "
        f"own diff {_RANGE_BASE}..{_RANGE_HEAD} shows: {changed!r}"
    )


class TestInjectionActuallyFires:
    """Proves the boundary test is a real detector, not a guard that always passes (this
    sub-issue's own instruction: "verify the test actually fails if a brain/ file were modified").

    Exercises the SAME ``_diff_paths``/comparison logic the tests above use, against a throwaway
    git repo built entirely in a tmp dir — never against this repository's own history, so running
    this test suite can never itself trip the real boundary check above by touching a real file
    under ``brain/`` or ``tools/``.
    """

    def _make_repo(self, tmp_path: Path) -> Path:
        repo = tmp_path / "repo"
        repo.mkdir()
        _git = lambda *args: subprocess.run(  # noqa: E731
            ["git", *args], cwd=repo, capture_output=True, text=True, check=True
        )
        _git("init", "-q")
        _git("config", "user.email", "test@example.com")
        _git("config", "user.name", "test")
        (repo / "src" / "concierge" / "brain").mkdir(parents=True)
        (repo / "src" / "concierge" / "tools").mkdir(parents=True)
        (repo / "src" / "concierge" / "transport").mkdir(parents=True)
        (repo / "src" / "concierge" / "brain" / "graph.py").write_text("# original\n")
        (repo / "src" / "concierge" / "tools" / "__init__.py").write_text("# original\n")
        (repo / "src" / "concierge" / "transport" / "runner.py").write_text("# original\n")
        _git("add", ".")
        _git("commit", "-q", "-m", "initial")
        _git("branch", "-q", "-m", "main")  # origin/main stands in as plain "main" here
        _git("checkout", "-q", "-b", "feature/realtime-voice-front")
        return repo

    def _diff_against_main(self, repo: Path, *paths: str) -> list[str]:
        """Runs the REAL ``_diff_paths`` against the throwaway repo, so the injection proves the
        shipped comparison fires — not a second copy of it that could drift from the real one.

        ``main`` and ``HEAD`` stand in for the pinned commit range: same two-endpoint diff, same
        parsing, only the endpoints differ.
        """
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", "HEAD^{commit}"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.stdout.strip(), "throwaway repo has no HEAD commit"
        # The real guard compares two COMMITS, so the injected edit has to be committed to sit
        # inside the range — mirroring how a feature's change reaches its own commit range.
        subprocess.run(["git", "add", "-A"], cwd=repo, capture_output=True, text=True, check=True)
        subprocess.run(
            ["git", "commit", "-q", "--allow-empty", "-m", "injected"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        )
        original_root = globals()["REPO_ROOT"]
        globals()["REPO_ROOT"] = repo
        try:
            return _diff_paths("main", "HEAD", *paths)
        finally:
            globals()["REPO_ROOT"] = original_root

    def test_a_transport_only_change_reports_clean(self, tmp_path: Path) -> None:
        repo = self._make_repo(tmp_path)
        (repo / "src" / "concierge" / "transport" / "runner.py").write_text("# changed\n")

        changed = self._diff_against_main(repo, "src/concierge/brain", "src/concierge/tools")

        assert changed == [], "a transport-only edit must not trip the brain/tools boundary check"

    def test_a_brain_file_edit_is_detected(self, tmp_path: Path) -> None:
        """The injection: modify a tracked file under ``brain/`` and prove the SAME comparison the
        real test above runs reports it as changed — i.e. the real test would have failed."""
        repo = self._make_repo(tmp_path)
        (repo / "src" / "concierge" / "brain" / "graph.py").write_text("# modified by injection\n")

        changed = self._diff_against_main(repo, "src/concierge/brain", "src/concierge/tools")

        assert changed == ["src/concierge/brain/graph.py"], (
            "a brain/ edit must be detected by the boundary diff — the injection did not fire"
        )

    def test_a_tools_file_edit_is_detected(self, tmp_path: Path) -> None:
        repo = self._make_repo(tmp_path)
        (repo / "src" / "concierge" / "tools" / "__init__.py").write_text(
            "# modified by injection\n"
        )

        changed = self._diff_against_main(repo, "src/concierge/brain", "src/concierge/tools")

        assert changed == ["src/concierge/tools/__init__.py"], (
            "a tools/ edit must be detected by the boundary diff — the injection did not fire"
        )
