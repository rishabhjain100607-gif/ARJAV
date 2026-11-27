"""
Signal functions for the 8 strategy families. Long-only cash equities.

Contract (look-ahead safety):
  Every function returns (state, score), arrays of shape (days, stocks), where
  state[t, i] is True if stock i should be held AFTER the close of day t, using
  only data up to and including day t (trailing windows only, never centred,
  never shifted backwards). The Backtester then trades on the NEXT day's open
  (a one-day shift), so no decision can use information from the future.
  tests/test_smoke.py proves this by corrupting all future data and checking
  that past signals do not change.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class Indicators:
    """Computes and memoises indicators for one MarketData object."""

    def __init__(self, md):
        self.md = md
        self._c = {}

    def _get(self, key, fn):
        if key not in self._c:
            self._c[key] = fn()
        return self._c[key]

    def df(self, field):
        return self._get(("df", field), lambda: pd.DataFrame(getattr(self.md, field)))

    def sma(self, n, field="close"):
        return self._get(("sma", field, n), lambda: self.df(field).rolling(n, min_periods=n).mean().values)

    def ema(self, n, field="close"):
        return self._get(("ema", field, n),
                         lambda: self.df(field).ewm(span=n, adjust=False, min_periods=n).mean().values)

    def std(self, n):
        return self._get(("std", n), lambda: self.df("close").rolling(n, min_periods=n).std(ddof=0).values)

    def prior_high(self, n):
        # highest high of the n days BEFORE today (today's high is excluded)
        return self._get(("phigh", n), lambda: self.df("high").rolling(n, min_periods=n).max().shift(1).values)

    def prior_low(self, n):
        return self._get(("plow", n), lambda: self.df("low").rolling(n, min_periods=n).min().shift(1).values)

    def prior_avg_volume(self, n):
        return self._get(("pvol", n), lambda: self.df("volume").rolling(n, min_periods=n).mean().shift(1).values)

    def rsi(self, n):
        def f():
            c = self.df("close")
            d = c.diff()
            up = d.clip(lower=0).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
            dn = (-d.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
            rs = up / dn.replace(0, np.nan)
            out = 100 - 100 / (1 + rs)
            out = out.where(dn != 0, 100.0)
            return out.where(up.notna()).values
        return self._get(("rsi", n), f)

    def ret(self, lookback, skip):
        def f():
            c = self.df("close")
            return (c.shift(skip) / c.shift(skip + lookback) - 1).values
        return self._get(("ret", lookback, skip), f)

    def bb_width_squeeze(self, n, k, lookback, pct):
        def f():
            mid = self.sma(n)
            width = pd.DataFrame(2 * k * self.std(n) / mid)
            thresh = width.rolling(lookback, min_periods=lookback).quantile(pct)
            sq = (width <= thresh).astype(float)
            # "recent squeeze": squeeze happened in the last 5 days (trailing)
            return (sq.rolling(5, min_periods=1).max() > 0).values
        return self._get(("bbsq", n, k, lookback, pct), f)

    def valid(self):
        return self._get(("valid",), lambda: np.isfinite(self.md.close))


def _gt(a, b):
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(a, nan=-np.inf) > np.nan_to_num(b, nan=np.inf)


def _lt(a, b):
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(a, nan=np.inf) < np.nan_to_num(b, nan=-np.inf)


def latch(entry: np.ndarray, exit_: np.ndarray) -> np.ndarray:
    """Stateful position: becomes True on entry, stays True until exit (exit wins ties)."""
    ev = np.full(entry.shape, np.nan)
    ev[entry] = 1.0
    ev[exit_] = 0.0
    st = pd.DataFrame(ev).ffill().fillna(0.0).values
    return st > 0.5


def _safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return a / b


# ------------------------------------------------------------------ families
def trend(ind, p):
    f = ind.sma(p["fast"]) if p["type"] == "sma" else ind.ema(p["fast"])
    s = ind.sma(p["slow"]) if p["type"] == "sma" else ind.ema(p["slow"])
    return _gt(f, s), _safe_div(f, s) - 1


def meanrev(ind, p):
    r = ind.rsi(p["rsi_n"])
    entry = _lt(r, np.full_like(r, p["entry"]))
    if p["filter"] == "sma200":
        entry &= _gt(ind.md.close, ind.sma(200))
    exit_ = _gt(r, np.full_like(r, p["exit"]))
    return latch(entry, exit_), p["exit"] - np.nan_to_num(r, nan=100.0)


def breakout(ind, p):
    c = ind.md.close
    hi = ind.prior_high(p["entry_n"])
    lo = ind.prior_low(p["exit_n"])
    return latch(_gt(c, hi), _lt(c, lo)), _safe_div(c, hi) - 1


def momentum(ind, p):
    r = ind.ret(p["lookback"], p["skip"])
    rank = pd.DataFrame(r).rank(axis=1, pct=True).values
    top = np.nan_to_num(rank, nan=0.0) >= 0.9
    D = r.shape[0]
    first = int(np.argmax(np.isfinite(r).any(axis=1))) if np.isfinite(r).any() else D
    rows = np.zeros(D, dtype=bool)
    rows[first::p["rebalance_days"]] = True
    ev = np.full(r.shape, np.nan)
    ev[rows] = top[rows].astype(float)
    st = pd.DataFrame(ev).ffill().fillna(0.0).values > 0.5
    return st, r


def squeeze(ind, p):
    c = ind.md.close
    mid = ind.sma(p["bb_n"])
    upper = mid + p["k"] * ind.std(p["bb_n"])
    sq = ind.bb_width_squeeze(p["bb_n"], p["k"], p["squeeze_lookback"], p["squeeze_pct"])
    entry = sq & _gt(c, upper)
    exit_ = _lt(c, mid)
    return latch(entry, exit_), _safe_div(c, upper) - 1


def macd(ind, p):
    m = ind.ema(p["fast"]) - ind.ema(p["slow"])
    key = ("macdsig", p["fast"], p["slow"], p["signal"])
    sig = ind._get(key, lambda: pd.DataFrame(m).ewm(span=p["signal"], adjust=False,
                                                     min_periods=p["signal"]).mean().values)
    st = _gt(m, sig)
    if p["zero_filter"]:
        st &= _gt(m, np.zeros_like(m))
    return st, _safe_div(m - sig, ind.md.close)


def volbreak(ind, p):
    c, v = ind.md.close, ind.md.volume
    hi = ind.prior_high(p["n"])
    lo = ind.prior_low(p["exit_n"])
    av = ind.prior_avg_volume(p["vol_n"])
    entry = _gt(c, hi) & _gt(v, p["vol_mult"] * av)
    return latch(entry, _lt(c, lo)), _safe_div(v, av)


BASE = {"trend": trend, "meanrev": meanrev, "breakout": breakout, "momentum": momentum,
        "squeeze": squeeze, "macd": macd, "volbreak": volbreak}


def compute(spec: dict, ind: Indicators):
    """Return (state, score) for a validated spec. Score ranks stocks when more
    are signalled than the position cap allows (higher = preferred)."""
    fam = spec["family"]
    if fam == "combo":
        p = spec["params"]
        sa, ca = BASE[p["a"]["family"]](ind, p["a"]["params"])
        sb, cb = BASE[p["b"]["family"]](ind, p["b"]["params"])
        st = (sa & sb) if p["op"] == "and" else (sa | sb)
        ra = pd.DataFrame(ca).rank(axis=1, pct=True).values
        rb = pd.DataFrame(cb).rank(axis=1, pct=True).values
        score = np.nan_to_num(ra, nan=0.0) + np.nan_to_num(rb, nan=0.0)
    else:
        st, score = BASE[fam](ind, spec["params"])
    st = st & ind.valid()
    return st, np.nan_to_num(np.asarray(score, dtype=float), nan=-1e9, posinf=1e9, neginf=-1e9)
