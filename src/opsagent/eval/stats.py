"""Statistical utilities: bootstrap CIs, paired tests, Wilson intervals, multiple-comparison control."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy import stats as sps


def bootstrap_ci(x: Sequence[float], stat: Callable[[np.ndarray], float] = np.mean, n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = np.array([stat(x[i]) for i in idx])
    return float(stat(x)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def paired_bootstrap_diff(x: Sequence[float], y: Sequence[float], n_boot: int = 2000, alpha: float = 0.05,
                          seed: int = 0) -> dict:
    """Mean of (x - y) over paired units (same episode seeds), bootstrap CI, Wilcoxon p-value.

    If every paired difference is exactly 0 the data carry no evidence of a difference and
    ``p_wilcoxon = 1.0`` (not NaN, which used to make Holm silently drop the hypothesis from m).
    ``p_wilcoxon`` is NaN only when the test cannot be run (fewer than 5 pairs with some non-zero
    difference); ``holm`` passes such untested hypotheses through without counting them.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("paired samples must have equal length")
    d = x - y
    m, lo, hi = bootstrap_ci(d, n_boot=n_boot, alpha=alpha, seed=seed)
    p = float("nan")
    if len(d) >= 1 and not np.any(d != 0):
        p = 1.0
    elif len(d) >= 5:
        p = float(sps.wilcoxon(d, zero_method="wilcox").pvalue)
    return {"mean_diff": m, "ci_low": lo, "ci_high": hi, "p_wilcoxon": p, "n": int(len(d))}


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    z = sps.norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(p), float(max(0.0, centre - half)), float(min(1.0, centre + half))


def holm(pvals: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values.

    Every non-NaN p-value (including ``p = 1.0`` from an all-zero paired difference) is a tested
    hypothesis and counts towards ``m``. NaN = test not run: passed through, not counted.
    """
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * p[i])
        running = max(running, val)
        out[i] = running
    return out.tolist()


def spearman_with_ci(x: Sequence[float], y: Sequence[float], n_boot: int = 1000, seed: int = 0) -> dict:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return {"rho": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": int(len(x))}
    rho = float(sps.spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if np.std(x[i]) > 0 and np.std(y[i]) > 0:
            boots.append(sps.spearmanr(x[i], y[i]).statistic)
    lo, hi = (np.quantile(boots, [0.025, 0.975]) if boots else (np.nan, np.nan))
    return {"rho": rho, "ci_low": float(lo), "ci_high": float(hi), "n": int(len(x))}


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """AUROC via the Mann-Whitney statistic (ties count 1/2). Labels: 1 = positive."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = sps.rankdata(np.concatenate([pos, neg]))
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def clustered_wilson_ci(successes: Sequence[float], trials: Sequence[float], alpha: float = 0.05
                        ) -> tuple[float, float, float]:
    """Wilson-type CI for a pooled rate ``sum(k_i)/sum(n_i)`` when trials are clustered (episodes).

    Hourly decisions within an episode are strongly dependent (shared state and demand), so the
    i.i.d. Wilson interval on the pooled decision count is far too narrow. This uses the
    ratio-estimator variance over clusters, ``Var(p) = G/(G-1) * sum_i (k_i - p n_i)^2 / (sum n)^2``,
    converts it to an effective sample size ``n_eff = p(1-p)/Var(p)`` (capped to [1 cluster, sum n])
    and applies the Wilson formula with ``(p, n_eff)``. When the empirical variance is degenerate
    (all clusters identical, e.g. 0 invalid anywhere) it is conservative: ``n_eff = G`` clusters.
    """
    k = np.asarray(successes, dtype=float)
    n = np.asarray(trials, dtype=float)
    keep = n > 0
    k, n = k[keep], n[keep]
    G = len(k)
    if G == 0 or n.sum() <= 0:
        return float("nan"), float("nan"), float("nan")
    N = float(n.sum())
    p = float(k.sum() / N)
    if G == 1:
        n_eff = 1.0
    else:
        var = G / (G - 1) * float(np.sum((k - p * n) ** 2)) / N**2
        n_eff = p * (1 - p) / var if var > 0 and 0 < p < 1 else float(G)
    n_eff = float(min(max(n_eff, 1.0), N))
    _, lo, hi = wilson_ci(p * n_eff, n_eff, alpha)  # k_eff is real-valued: Wilson formula is continuous in k
    return p, lo, hi


def cluster_bootstrap_rate_ci(successes: Sequence[float], trials: Sequence[float], n_boot: int = 2000,
                              alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Percentile CI of the pooled rate sum(k)/sum(n), resampling whole clusters (episodes)."""
    k = np.asarray(successes, dtype=float)
    n = np.asarray(trials, dtype=float)
    keep = n > 0
    k, n = k[keep], n[keep]
    if len(k) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(k), size=(n_boot, len(k)))
    rates = k[idx].sum(1) / n[idx].sum(1)
    return float(k.sum() / n.sum()), float(np.quantile(rates, alpha / 2)), float(np.quantile(rates, 1 - alpha / 2))
