from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Interval:
    point: float
    low: float
    high: float
    n_seeds: int
    n_items: int
    level: float = 0.95

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0.0 or self.high < 0.0

    def __str__(self) -> str:
        return (f"{self.point:.4f} [{self.low:.4f}, {self.high:.4f}] "
                f"({self.level:.0%}, {self.n_seeds} seeds, {self.n_items} items)")


def hierarchical_bootstrap(groups, statistic=np.mean, resamples: int = 10_000,
                           level: float = 0.95, seed: int = 0) -> Interval:

    groups = [np.asarray(g, dtype=float) for g in groups if len(g)]
    if not groups:
        raise ValueError("no data")
    rng = np.random.default_rng(seed)
    pooled = np.concatenate(groups)
    point = float(statistic(pooled))

    n_seeds = len(groups)
    draws = np.empty(resamples, dtype=float)
    for b in range(resamples):
        picked = rng.integers(0, n_seeds, n_seeds)
        parts = []
        for i in picked:
            g = groups[i]
            parts.append(g[rng.integers(0, len(g), len(g))])
        draws[b] = statistic(np.concatenate(parts))
    alpha = (1.0 - level) / 2.0
    return Interval(point=point, low=float(np.quantile(draws, alpha)),
                    high=float(np.quantile(draws, 1.0 - alpha)),
                    n_seeds=n_seeds, n_items=int(pooled.size), level=level)


def paired_difference(a_groups, b_groups, resamples: int = 10_000,
                      level: float = 0.95, seed: int = 0) -> Interval:

    diffs = []
    for ga, gb in zip(a_groups, b_groups):
        ga, gb = np.asarray(ga, dtype=float), np.asarray(gb, dtype=float)
        if ga.shape != gb.shape:
            raise ValueError("paired groups must align request-for-request")
        diffs.append(ga - gb)
    return hierarchical_bootstrap(diffs, resamples=resamples, level=level, seed=seed)


@dataclass
class McNemarResult:
    b: int
    c: int
    statistic: float
    p_value: float
    exact: bool

    def __str__(self) -> str:
        kind = "exact" if self.exact else "chi2(1), continuity-corrected"
        return f"b={self.b} c={self.c} p={self.p_value:.4g} ({kind})"


def mcnemar(a_success, b_success, exact_threshold: int = 25) -> McNemarResult:

    a = np.asarray(a_success, dtype=bool)
    b = np.asarray(b_success, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("McNemar needs paired outcomes of equal length")
    n_b = int(np.sum(a & ~b))
    n_c = int(np.sum(b & ~a))
    total = n_b + n_c
    if total == 0:
        return McNemarResult(n_b, n_c, 0.0, 1.0, True)

    if total < exact_threshold:
        tail = sum(math.comb(total, k) for k in range(min(n_b, n_c) + 1))
        p = min(1.0, 2.0 * tail / (2 ** total))
        return McNemarResult(n_b, n_c, float(min(n_b, n_c)), p, True)

    stat = (abs(n_b - n_c) - 1.0) ** 2 / total
    try:
        from scipy.stats import chi2
        p = float(chi2.sf(stat, 1))
    except ImportError:
        p = math.erfc(math.sqrt(stat / 2.0))
    return McNemarResult(n_b, n_c, float(stat), p, False)


def holm(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:

    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out: dict[str, dict] = {}
    still_rejecting = True
    for rank, (name, p) in enumerate(ordered):
        threshold = alpha / (m - rank)
        if still_rejecting and p <= threshold:
            reject = True
        else:
            reject, still_rejecting = False, False
        out[name] = {"p": p, "threshold": threshold, "reject": reject, "rank": rank + 1}
    return out
