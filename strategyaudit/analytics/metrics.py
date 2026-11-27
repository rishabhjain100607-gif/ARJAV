"""Performance metrics. All inputs are DAILY simple returns, net of costs."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import config

T = config.TRADING_DAYS


def sharpe(r, rf_d=0.0):
    x = np.asarray(r, dtype=float) - rf_d
    sd = x.std()
    return float(x.mean() / sd * np.sqrt(T)) if sd > 0 and len(x) > 2 else 0.0


def sharpe_rows(R: np.ndarray, rf_d=0.0) -> np.ndarray:
    """Annualised Sharpe for each row of a (strategies, days) matrix."""
    X = R.astype(np.float64) - rf_d
    mu = X.mean(axis=1)
    sd = X.std(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(sd > 0, mu / sd * np.sqrt(T), 0.0)
    return s


def cagr(r):
    r = np.asarray(r, dtype=float)
    if len(r) == 0:
        return 0.0
    g = np.prod(1 + r)
    yrs = len(r) / T
    return float(g ** (1 / yrs) - 1) if g > 0 else -1.0


def equity(r):
    return np.cumprod(1 + np.asarray(r, dtype=float))


def drawdown(r):
    e = equity(r)
    peak = np.maximum.accumulate(e)
    return e / peak - 1.0


def max_drawdown(r):
    return float(drawdown(r).min()) if len(r) else 0.0


def sortino(r, rf_d=0.0):
    x = np.asarray(r, dtype=float) - rf_d
    dn = np.sqrt(np.mean(np.minimum(x, 0) ** 2))
    return float(x.mean() / dn * np.sqrt(T)) if dn > 0 else 0.0


def monthly_returns(r, dates) -> pd.Series:
    s = pd.Series(np.asarray(r, dtype=float), index=pd.DatetimeIndex(dates))
    return (1 + s).resample("ME").prod() - 1


def full_metrics(r, bench_r, dates, rf_d, trades=None, turnover=None, n_trades=None) -> dict:
    """The complete metric set for one strategy over one period."""
    r = np.asarray(r, dtype=float)
    b = np.asarray(bench_r, dtype=float)
    x, bx = r - rf_d, b - rf_d
    vol = float(r.std() * np.sqrt(T))
    mdd = max_drawdown(r)
    cg = cagr(r)
    if bx.var() > 0:
        beta = float(np.cov(x, bx)[0, 1] / bx.var())
    else:
        beta = 0.0
    alpha = float((x.mean() - beta * bx.mean()) * T)
    active = r - b
    ir = float(active.mean() / active.std() * np.sqrt(T)) if active.std() > 0 else 0.0
    p95, p5 = np.percentile(r, 95), np.percentile(r, 5)
    tail = float(abs(p95) / abs(p5)) if p5 != 0 else 0.0
    m = monthly_returns(r, dates)
    out = {
        "cagr": cg, "vol": vol, "sharpe": sharpe(r, rf_d), "sortino": sortino(r, rf_d),
        "max_dd": mdd, "calmar": float(cg / abs(mdd)) if mdd < 0 else 0.0,
        "beta": beta, "alpha": alpha, "info_ratio": ir, "tail_ratio": tail,
        "best_month": float(m.max()) if len(m) else 0.0,
        "worst_month": float(m.min()) if len(m) else 0.0,
        "bench_cagr": cagr(b), "excess_cagr_vs_bench": cg - cagr(b),
        "skew": float(stats.skew(r)) if len(r) > 3 else 0.0,
        "kurtosis": float(stats.kurtosis(r, fisher=False)) if len(r) > 3 else 3.0,
    }
    if trades is not None and len(trades):
        wins, losses = trades[trades > 0], trades[trades <= 0]
        out.update({
            "win_rate": float(len(wins) / len(trades)),
            "profit_factor": float(wins.sum() / abs(losses.sum())) if losses.sum() != 0 else float("inf"),
            "avg_win": float(wins.mean()) if len(wins) else 0.0,
            "avg_loss": float(losses.mean()) if len(losses) else 0.0,
            "trades_measured": int(len(trades)),
        })
    if n_trades is not None:
        out["n_trades"] = int(n_trades)
    if turnover is not None:
        out["turnover_annual"] = float(turnover)
    return out


def rolling_sharpe(r, rf_d, window=T):
    s = pd.Series(np.asarray(r, dtype=float) - rf_d)
    mu = s.rolling(window).mean()
    sd = s.rolling(window).std(ddof=0)
    return (mu / sd * np.sqrt(T)).values
