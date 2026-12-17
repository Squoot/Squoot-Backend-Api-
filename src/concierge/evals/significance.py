"""Is the difference between two eval runs real, or luck? (``diff``'s significance section.)

Two same-commit runs of golden v3 at k=3 passed 80 and 83 of 117 cases. A raw count difference
therefore says little; this module turns a paired comparison into a verdict. Pure stdlib.

Inputs are paired per case (:class:`CasePair`): the same case, the same repetitions in scope, on
both sides. ``case_diff`` builds them from two records, dropping a repetition from both sides when
either attempt was a model/runtime error.

- **pass^k, exact McNemar.** A case passes pass^k when every attempt in scope passed. Discordant
  cases are ``fixed`` (b: failed before, passes now) and ``regressed`` (c: the reverse). The
  two-sided exact p-value is ``min(1, 2 * P(X <= min(b, c)))`` for ``X ~ Binomial(b + c, 1/2)``.
- **Per attempt, exact McNemar.** Attempts are paired by repetition index. Repetitions of one case
  are not independent, so this p-value is optimistic: a diagnostic, never the verdict.
- **Attempt pass rate, case-clustered percentile bootstrap.** Whole cases are resampled with
  replacement (``random.Random(seed)``, ``resamples`` draws) and the pooled attempt pass-rate
  difference is recomputed; the CI is the ``alpha/2`` and ``1 - alpha/2`` percentiles. The same
  draws give a CI for the pass^k rate difference.
- **Verdict.** ``improved`` only when the pass^k McNemar p < alpha with b > c *and* the attempt
  pass-rate CI lies wholly above 0; ``regressed`` the mirror image; otherwise ``no detectable
  difference``. Two independent readings must agree before a difference is called.

A/A: two records of the same commit, model and graders should read ``no detectable difference``.
If they do not, the harness is noisier than the test assumes; fix that before comparing anything.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

ALPHA = 0.05
RESAMPLES = 10_000
SEED = 20261215


@dataclass(frozen=True)
class CasePair:
    """One case's comparable evidence. ``attempts`` pairs the verdicts by repetition index
    (``None`` when the records do not say which attempts passed)."""

    case_id: str
    repetitions: int
    passing_before: int
    passing_after: int
    attempts: tuple[tuple[bool, bool], ...] | None = None

    @property
    def pass_k_before(self) -> bool:
        return self.passing_before == self.repetitions

    @property
    def pass_k_after(self) -> bool:
        return self.passing_after == self.repetitions


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for ``b`` and ``c`` discordant pairs (1.0 when none)."""
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return min(1.0, 2 * tail / (1 << n))


def _percentile_ci(stats: list[float], alpha: float) -> tuple[float, float]:
    ordered = sorted(stats)
    count = len(ordered)
    low = ordered[min(count - 1, math.floor(alpha / 2 * count))]
    high = ordered[max(0, math.ceil((1 - alpha / 2) * count) - 1)]
    return low, high


def bootstrap_cis(
    pairs: Sequence[CasePair],
    *,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    alpha: float = ALPHA,
) -> dict[str, tuple[float, float]]:
    """Case-clustered percentile CIs for the attempt pass-rate and pass^k-rate differences
    (after minus before), from the same ``resamples`` draws of whole cases."""
    if not pairs:
        raise ValueError("no cases to resample")
    if resamples < 1:
        raise ValueError("resamples must be >= 1")
    rng = random.Random(seed)
    indices = range(len(pairs))
    reps = [p.repetitions for p in pairs]
    gains = [p.passing_after - p.passing_before for p in pairs]
    flips = [int(p.pass_k_after) - int(p.pass_k_before) for p in pairs]
    attempt_stats: list[float] = []
    pass_k_stats: list[float] = []
    for _ in range(resamples):
        draw = rng.choices(indices, k=len(pairs))
        attempts = sum(reps[i] for i in draw)
        attempt_stats.append(sum(gains[i] for i in draw) / attempts if attempts else 0.0)
        pass_k_stats.append(sum(flips[i] for i in draw) / len(draw))
    return {
        "attempt_rate": _percentile_ci(attempt_stats, alpha),
        "pass_k_rate": _percentile_ci(pass_k_stats, alpha),
    }


def compare_pairs(
    pairs: Sequence[CasePair],
    *,
    alpha: float = ALPHA,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    excluded: int = 0,
) -> dict[str, Any]:
    """The significance block for ``pairs``. ``excluded`` counts cases left out upstream (no
    comparable attempt, or a pass count the records cannot recover); it is reported, not used."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    pairs = [p for p in pairs if p.repetitions > 0]
    n = len(pairs)
    result: dict[str, Any] = {
        "alpha": alpha,
        "resamples": resamples,
        "seed": seed,
        "cases": n,
        "excluded_cases": excluded,
    }
    if n == 0:
        result.update(
            pass_k=None, attempts=None, verdict="no detectable difference", note="no cases"
        )
        result["verdict_line"] = _verdict_line(result)
        return result
    k = max(p.repetitions for p in pairs)
    fixed = sum(1 for p in pairs if p.pass_k_after and not p.pass_k_before)
    regressed = sum(1 for p in pairs if p.pass_k_before and not p.pass_k_after)
    before_k = sum(p.pass_k_before for p in pairs)
    after_k = sum(p.pass_k_after for p in pairs)
    cis = bootstrap_cis(pairs, resamples=resamples, seed=seed, alpha=alpha)
    result["pass_k"] = {
        "k": k,
        "before": before_k,
        "after": after_k,
        "fixed": fixed,
        "regressed": regressed,
        "p_value": mcnemar_exact(fixed, regressed),
        "delta": (after_k - before_k) / n,
        "ci": list(cis["pass_k_rate"]),
    }
    attempts = sum(p.repetitions for p in pairs)
    passed_before = sum(p.passing_before for p in pairs)
    passed_after = sum(p.passing_after for p in pairs)
    paired = [p for p in pairs if p.attempts is not None]
    pairs_flat = [pair for p in paired for pair in p.attempts or ()]
    attempt_fixed = sum(1 for old, new in pairs_flat if new and not old)
    attempt_regressed = sum(1 for old, new in pairs_flat if old and not new)
    result["attempts"] = {
        "n": attempts,
        "before": passed_before,
        "after": passed_after,
        "delta": (passed_after - passed_before) / attempts,
        "ci": list(cis["attempt_rate"]),
        "paired_cases": len(paired),
        "paired_attempts": len(pairs_flat),
        "fixed": attempt_fixed,
        "regressed": attempt_regressed,
        "p_value": mcnemar_exact(attempt_fixed, attempt_regressed) if pairs_flat else None,
    }
    significant = result["pass_k"]["p_value"] < alpha
    low, high = cis["attempt_rate"]
    if significant and fixed > regressed and low > 0:
        verdict = "improved"
    elif significant and regressed > fixed and high < 0:
        verdict = "regressed"
    else:
        verdict = "no detectable difference"
    result["verdict"] = verdict
    result["verdict_line"] = _verdict_line(result)
    return result


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def _pts(value: float) -> str:
    return f"{100 * value:+.1f}"


def _p(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3g}"


def _verdict_line(result: dict[str, Any]) -> str:
    alpha = result["alpha"]
    head = (
        f"{result['verdict']} at alpha={alpha:g}"
        if result["verdict"] == "no detectable difference"
        else f"{result['verdict']} (alpha={alpha:g})"
    )
    pass_k = result["pass_k"]
    if pass_k is None:
        return f"{head}: no comparable cases"
    attempts = result["attempts"]
    confidence = f"{100 * (1 - alpha):g}%"
    return (
        f"{head}: pass^{pass_k['k']} {pass_k['before']} → {pass_k['after']} of "
        f"{result['cases']} (fixed {pass_k['fixed']}, regressed {pass_k['regressed']}, "
        f"McNemar p={_p(pass_k['p_value'])}); attempts {attempts['before']} → "
        f"{attempts['after']} of {attempts['n']} ({_pts(attempts['delta'])} pts, "
        f"{confidence} CI {_pts(attempts['ci'][0])} to {_pts(attempts['ci'][1])})"
    )


def format_significance(block: dict[str, Any], *, label: str) -> list[str]:
    """Markdown lines for one significance block (overall or one split)."""
    lines = [f"**{label}:** {block['verdict_line']}"]
    pass_k, attempts = block["pass_k"], block["attempts"]
    if pass_k is None:
        return lines
    confidence = f"{100 * (1 - block['alpha']):g}%"
    lines += [
        "",
        f"- pass^{pass_k['k']} rate {_pct(pass_k['before'] / block['cases'])} → "
        f"{_pct(pass_k['after'] / block['cases'])} ({_pts(pass_k['delta'])} pts, {confidence} CI "
        f"{_pts(pass_k['ci'][0])} to {_pts(pass_k['ci'][1])}); exact McNemar b={pass_k['fixed']} "
        f"fixed, c={pass_k['regressed']} regressed, p={_p(pass_k['p_value'])}",
        f"- attempt pass rate {_pct(attempts['before'] / attempts['n'])} → "
        f"{_pct(attempts['after'] / attempts['n'])}; per-attempt McNemar over "
        f"{attempts['paired_attempts']} paired attempt(s) b={attempts['fixed']}, "
        f"c={attempts['regressed']}, p={_p(attempts['p_value'])} (attempts of one case are not "
        "independent: diagnostic only)",
    ]
    if block["excluded_cases"]:
        lines.append(
            f"- {block['excluded_cases']} case(s) left out: no comparable attempt or pass count"
        )
    return lines
