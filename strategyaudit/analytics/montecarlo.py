"""
Monte Carlo (block bootstrap) and multiple-testing statistics.

  * block_bootstrap    : 10,000 resampled 1-year paths, keeping 10-day blocks so
                         volatility clustering / autocorrelation survives.
  * deflated_sharpe    : Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio.
  * psr_pvalues + benjamini_hochberg : False Discovery Rate control.
  * pbo_cscv           : Probability of Backtest Overfitting via Combinatorially
                         Symmetric Cross-Validation (Bailey, Borwein, Lopez de
                         Prado, Zhu 2016).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy import stats

import config

EULER_GAMMA = 0.5772156649015329


# ------------------------------------------------------------------ bootstrap
def block_bootstrap(r, n_paths=None, block=None, horizon=None, seed=0, keep_paths=False):
    n_paths = n_paths or config.MC_PATHS
    block = block or config.MC_BLOCK
    horizon = horizon or config.MC_HORIZON
    r = np.asarray(r, dtype=float)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(horizon / block))
    starts = rng.integers(0, max(1, len(r) - block), size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_paths, -1)[:, :horizon]
    paths = r[idx]
    eq = np.cumprod(1 + paths, axis=1)
    final = eq[:, -1] - 1.0
    peak = np.maximum.accumulate(eq, axis=1)
    mdd = (eq / peak - 1.0).min(axis=1)
    q = np.percentile(eq, [5, 25, 50, 75, 95], axis=0)
    out = {
        "prob_loss": float((final < 0).mean()),
        "p5_return": float(np.percentile(final, 5)),
        "median_return": float(np.median(final)),
        "p95_return": float(np.percentile(final, 95)),
        "p95_max_dd": float(np.percentile(mdd, 5)),   # 95th-percentile WORST drawdown
        "fan": {k: q[i].tolist() for i, k in enumerate(["p5", "p25", "p50", "p75", "p95"])},
        "n_paths": int(n_paths), "block": int(block), "horizon": int(horizon),
    }
    if keep_paths:
        out["sample_paths"] = eq[:60].tolist()
    return out


# ------------------------------------------------------------------ deflated Sharpe
def _moments(X):
    mu = X.mean(axis=1)
    sd = X.std(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (X - mu[:, None]) / np.where(sd > 0, sd, 1)[:, None]
    skew = (z ** 3).mean(axis=1)
    kurt = (z ** 4).mean(axis=1)
    sr = np.where(sd > 0, mu / np.where(sd > 0, sd, 1), 0.0)
    return sr, skew, kurt


def _psr_z(sr, sr0, skew, kurt, n):
    denom = 1 - skew * sr + (kurt - 1) / 4.0 * sr ** 2
    denom = np.sqrt(np.clip(denom, 1e-12, None))
    return (sr - sr0) * np.sqrt(max(n - 1, 1)) / denom


def expected_max_sharpe(var_sr, n_trials):
    """Expected maximum of n_trials Sharpe ratios under the null (true SR = 0)."""
    n = max(int(n_trials), 2)
    return np.sqrt(var_sr) * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1.0 / n)
                              + EULER_GAMMA * stats.norm.ppf(1 - 1.0 / (n * np.e)))


def effective_trials(X: np.ndarray, chunk: int = 4000) -> float:
    """
    Effective number of independent trials among correlated strategies
    (Li & Ji 2005 eigenvalue method). The non-zero eigenvalues of the
    (strategies x strategies) correlation matrix equal those of the much smaller
    (days x days) Gram matrix, so this is exact for every strategy tried.
    """
    X = np.asarray(X, dtype=np.float64)
    sd = X.std(axis=1)
    keep = sd > 1e-12
    if keep.sum() < 2:
        return float(max(keep.sum(), 1))
    T = X.shape[1]
    G = np.zeros((T, T))
    idx = np.where(keep)[0]
    for a in range(0, len(idx), chunk):
        rows = idx[a:a + chunk]
        Z = (X[rows] - X[rows].mean(axis=1, keepdims=True)) / sd[rows, None]
        G += Z.T @ Z
    lam = np.clip(np.linalg.eigvalsh(G / T), 0, None)
    m_eff = float(np.sum((lam >= 1).astype(float) + (lam - np.floor(lam))))
    return min(max(m_eff, 1.0), float(keep.sum()))


def deflated_sharpe(X: np.ndarray, n_trials: float, variance: str = "null"):
    """
    Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014).
    X: (strategies, days) DAILY excess returns.
    n_trials: number of (independent) trials searched over.
    variance: "null" = spread of Sharpe estimates that pure luck produces over T days
              (1/(T-1)); "cross_sectional" = variance of the trials' Sharpe estimates.
    Returns (dsr, sr0_daily, sr_daily).
    """
    sr, skew, kurt = _moments(X.astype(np.float64))
    T = X.shape[1]
    if variance == "cross_sectional":
        var_sr = float(np.var(sr)) if len(sr) > 1 else 0.0
    else:
        var_sr = 1.0 / max(T - 1, 1)
    sr0 = expected_max_sharpe(var_sr, n_trials)
    z = _psr_z(sr, sr0, skew, kurt, T)
    return stats.norm.cdf(z), float(sr0), sr


def psr_pvalues(X: np.ndarray) -> np.ndarray:
    """One-sided p-value of H0: true Sharpe <= 0 (Probabilistic Sharpe Ratio)."""
    sr, skew, kurt = _moments(X.astype(np.float64))
    z = _psr_z(sr, 0.0, skew, kurt, X.shape[1])
    return 1 - stats.norm.cdf(z)


def benjamini_hochberg(p: np.ndarray, q: float) -> np.ndarray:
    """Boolean mask of discoveries at false discovery rate q."""
    p = np.asarray(p)
    n = len(p)
    if n == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    thresh = q * np.arange(1, n + 1) / n
    passed = p[order] <= thresh
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    mask = np.zeros(n, dtype=bool)
    mask[order[:k]] = True
    return mask


# ------------------------------------------------------------------ PBO / CSCV
def pbo_cscv(X: np.ndarray, n_blocks: int = None, max_strats: int = 6000, seed: int = 0):
    """
    X: (strategies, days) excess returns over the selection period.
    Splits time into n_blocks; for every way of choosing half the blocks as
    in-sample, picks the best in-sample strategy and records where it ranks
    out-of-sample. PBO = share of splits where the IS winner ranks below the
    OOS median. 0 = no overfitting, 0.5 = selection is a coin flip, >0.5 worse.
    """
    n_blocks = n_blocks or config.PBO_BLOCKS
    X = X.astype(np.float64)
    N, D = X.shape
    if N < 3 or D < n_blocks * 5:
        return None
    if N > max_strats:
        rng = np.random.default_rng(seed)
        X = X[rng.choice(N, max_strats, replace=False)]
        N = max_strats
    edges = np.linspace(0, D, n_blocks + 1).astype(int)
    S1 = np.stack([X[:, a:b].sum(1) for a, b in zip(edges[:-1], edges[1:])])     # (B, N)
    S2 = np.stack([(X[:, a:b] ** 2).sum(1) for a, b in zip(edges[:-1], edges[1:])])
    cnt = np.diff(edges).astype(float)
    combos = np.array(list(combinations(range(n_blocks), n_blocks // 2)))
    M = np.zeros((len(combos), n_blocks))
    M[np.arange(len(combos))[:, None], combos] = 1.0
    logits, is_best, oos_best = [], [], []
    chunk = max(1, int(2e7 // max(N, 1)))
    for i in range(0, len(M), chunk):
        m = M[i:i + chunk]
        n_is = m @ cnt
        mu_is = (m @ S1) / n_is[:, None]
        sd_is = np.sqrt(np.clip((m @ S2) / n_is[:, None] - mu_is ** 2, 1e-18, None))
        sr_is = mu_is / sd_is
        mo = 1 - m
        n_os = mo @ cnt
        mu_os = (mo @ S1) / n_os[:, None]
        sd_os = np.sqrt(np.clip((mo @ S2) / n_os[:, None] - mu_os ** 2, 1e-18, None))
        sr_os = mu_os / sd_os
        best = sr_is.argmax(axis=1)
        rows = np.arange(len(m))
        best_os = sr_os[rows, best]
        rank = (sr_os < best_os[:, None]).sum(1) + 1
        w = rank / (N + 1.0)
        logits.append(np.log(w / (1 - w)))
        is_best.append(sr_is[rows, best] * np.sqrt(config.TRADING_DAYS))
        oos_best.append(best_os * np.sqrt(config.TRADING_DAYS))
    lg = np.concatenate(logits)
    isb, osb = np.concatenate(is_best), np.concatenate(oos_best)
    slope = float(np.polyfit(isb, osb, 1)[0]) if np.std(isb) > 0 else 0.0
    return {
        "pbo": float((lg <= 0).mean()), "n_splits": int(len(lg)), "n_strategies": int(N),
        "logits": lg.tolist(), "is_best_sharpe_mean": float(isb.mean()),
        "oos_of_is_best_sharpe_mean": float(osb.mean()), "degradation_slope": slope,
        "prob_oos_loss_of_is_best": float((osb < 0).mean()),
    }
