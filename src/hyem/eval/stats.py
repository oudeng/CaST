"""Bootstrap confidence intervals and paired significance tests.

R0 reported single-run point estimates with no confidence intervals and no
significance tests (Reviewer 2 comment 3, Reviewer 3). Everything here operates
on per-query score vectors, which `results/per_query_*.csv` already provides,
so no retraining is needed.

All randomness is seeded; `bootstrap_ci` with the same inputs and seed returns
the same interval every time.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_N_BOOT = 10000
DEFAULT_SEED = 12345


@dataclass
class Estimate:
    """A point estimate with a bootstrap confidence interval."""
    n: int
    mean: float
    lo: float
    hi: float

    def as_dict(self, prefix: str = "") -> Dict[str, float]:
        d = asdict(self)
        return {f"{prefix}{k}": v for k, v in d.items()} if prefix else d

    def fmt(self, digits: int = 3) -> str:
        return f"{self.mean:.{digits}f} [{self.lo:.{digits}f}, {self.hi:.{digits}f}] (n={self.n})"


def bootstrap_ci(
    x: Sequence[float],
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
    statistic: Callable[[np.ndarray], float] = np.mean,
) -> Estimate:
    """Percentile bootstrap CI for a statistic of one sample.

    Resamples queries (the unit of analysis), not individual judgements.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    n = int(x.size)
    if n == 0:
        return Estimate(0, float("nan"), float("nan"), float("nan"))
    if n == 1:
        v = float(statistic(x))
        return Estimate(1, v, v, v)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = statistic(x[idx], axis=1) if statistic is np.mean else np.array(
        [statistic(x[i]) for i in idx]
    )
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Estimate(n, float(statistic(x)), float(lo), float(hi))


def paired_bootstrap_diff(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> Estimate:
    """Bootstrap CI for the paired mean difference a - b.

    `a` and `b` must be aligned on the same queries. Resampling is paired, so
    the interval accounts for the correlation between the two systems.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"paired inputs must align: {a.shape} vs {b.shape}")
    d = a - b
    d = d[~np.isnan(d)]
    return bootstrap_ci(d, n_boot=n_boot, alpha=alpha, seed=seed)


def wilcoxon_signed_rank(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, int]:
    """Two-sided paired Wilcoxon signed-rank test of a vs b.

    Returns (statistic, p_value, n_nonzero). Pairs with zero difference are
    dropped, which is the standard Wilcoxon treatment. Returns p=nan when no
    non-zero differences remain (i.e. the two systems rank identically).
    """
    from scipy.stats import wilcoxon

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    d = d[~np.isnan(d)]
    nz = d[d != 0]
    if nz.size == 0:
        return float("nan"), float("nan"), 0
    try:
        stat, p = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
    except ValueError:
        return float("nan"), float("nan"), int(nz.size)
    return float(stat), float(p), int(nz.size)


def holm_correction(pvals: Sequence[float], alpha: float = 0.05) -> Dict[str, np.ndarray]:
    """Holm-Bonferroni step-down correction for a family of tests.

    NaN p-values (tests that could not be run) are carried through as NaN and
    excluded from the family size, so they neither inflate nor deflate the
    correction applied to the tests that did run.
    """
    p = np.asarray(pvals, dtype=np.float64)
    out_adj = np.full(p.shape, np.nan)
    out_rej = np.zeros(p.shape, dtype=bool)

    valid = np.where(~np.isnan(p))[0]
    m = valid.size
    if m == 0:
        return {"p_adjusted": out_adj, "reject": out_rej, "n_tests": 0}

    order = valid[np.argsort(p[valid])]
    running = 0.0
    for rank, i in enumerate(order):
        adj = (m - rank) * p[i]
        running = max(running, adj)          # enforce monotonicity
        out_adj[i] = min(1.0, running)
        out_rej[i] = out_adj[i] <= alpha

    # Holm is step-down: once a hypothesis fails, all later ones fail too.
    failed = False
    for i in order:
        if failed:
            out_rej[i] = False
        elif not out_rej[i]:
            failed = True

    return {"p_adjusted": out_adj, "reject": out_rej, "n_tests": int(m)}


def compare_systems(
    per_query: Dict[str, Sequence[float]],
    system_a: str,
    system_b: str,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> Dict[str, float]:
    """Full paired comparison of two systems on one metric.

    `per_query` maps system name -> per-query scores, aligned across systems.
    Returns point estimates with CIs for each system, the paired difference
    with its CI, and the Wilcoxon p-value (uncorrected; apply Holm across the
    family afterwards).
    """
    a = np.asarray(per_query[system_a], dtype=np.float64)
    b = np.asarray(per_query[system_b], dtype=np.float64)
    est_a = bootstrap_ci(a, n_boot=n_boot, seed=seed)
    est_b = bootstrap_ci(b, n_boot=n_boot, seed=seed)
    diff = paired_bootstrap_diff(a, b, n_boot=n_boot, seed=seed)
    stat, p, n_nz = wilcoxon_signed_rank(a, b)
    return {
        "n": est_a.n,
        f"{system_a}_mean": est_a.mean, f"{system_a}_lo": est_a.lo, f"{system_a}_hi": est_a.hi,
        f"{system_b}_mean": est_b.mean, f"{system_b}_lo": est_b.lo, f"{system_b}_hi": est_b.hi,
        "diff_mean": diff.mean, "diff_lo": diff.lo, "diff_hi": diff.hi,
        "wilcoxon_stat": stat, "p_value": p, "n_nonzero": n_nz,
    }
