"""
BACKTESTER agent — turns a strategy spec into a daily return series, with costs.

Execution model (no look-ahead):
  * Signals are computed at the CLOSE of day t (families.py).
  * Orders execute at the OPEN of day t+1 (the one-day shift).
  * The overnight gap (close t -> open t+1) is earned by the OLD position,
    the intraday move (open t+1 -> close t+1) by the NEW position.
  * Equal weight across signalled stocks, at most MAX_POSITIONS (ranked by the
    family's own signal strength).
  * Costs = |change in weights| x COST_PER_SIDE x cost multiplier, every day.
  * Idle cash earns the risk-free rate (config.CASH_EARNS_RF).
Because costs are linear in turnover, net returns at k x costs are exactly
gross - k x cost, so the Skeptic's cost stress test is an exact re-run.
"""
from __future__ import annotations

import warnings

import numpy as np
from joblib import Parallel, delayed

import config
from strategies import families


# ------------------------------------------------------------------ helpers
def _apply_rebalance(state: np.ndarray, every: int) -> np.ndarray:
    if every <= 1:
        return state
    out = state.copy()
    D = state.shape[0]
    for start in range(0, D, every):
        out[start:start + every] = state[start]
    return out


def _apply_stop(state: np.ndarray, close: np.ndarray, sl: float) -> np.ndarray:
    """Exit a stock once its close falls sl below the entry close; stay out until
    the raw signal switches off and on again. Path-dependent, so loops over days."""
    D, S = state.shape
    out = np.zeros_like(state)
    held = np.zeros(S, dtype=bool)
    stopped = np.zeros(S, dtype=bool)
    entry_px = np.full(S, np.nan)
    c = np.nan_to_num(close, nan=0.0)
    for t in range(D):
        s = state[t]
        stopped &= s
        allowed = s & ~stopped
        new = allowed & ~held
        entry_px[new] = c[t, new]
        hit = allowed & (c[t] < entry_px * (1.0 - sl))
        stopped |= hit
        allowed &= ~hit
        out[t] = allowed
        held = allowed
    return out


def _cap_positions(state: np.ndarray, score: np.ndarray, k: int) -> np.ndarray:
    counts = state.sum(axis=1)
    if counts.max(initial=0) <= k:
        return state
    out = state.copy()
    rows = np.where(counts > k)[0]
    sc = np.where(state[rows], score[rows], -np.inf)
    top = np.argpartition(-sc, k - 1, axis=1)[:, :k]
    sel = np.zeros_like(sc, dtype=bool)
    np.put_along_axis(sel, top, True, axis=1)
    out[rows] = sel & state[rows]
    return out


class ReturnsCache:
    """Per-stock overnight and intraday returns, computed once per MarketData."""

    def __init__(self, md):
        o, c = md.open, md.close
        prev_c = np.vstack([np.full((1, c.shape[1]), np.nan), c[:-1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            self.on = np.nan_to_num(o / prev_c - 1.0, nan=0.0, posinf=0.0, neginf=0.0)
            self.id = np.nan_to_num(c / o - 1.0, nan=0.0, posinf=0.0, neginf=0.0)
        self.on = np.clip(self.on, -0.6, 0.6)
        self.id = np.clip(self.id, -0.6, 0.6)


# ------------------------------------------------------------------ core
def weights_for(spec: dict, ind: families.Indicators) -> np.ndarray:
    """Target weights decided at each close (before the execution shift)."""
    md = ind.md
    state, score = families.compute(spec, ind)
    if spec.get("rebalance") == "weekly":
        state = _apply_rebalance(state, 5)
    if spec.get("stop_loss"):
        state = _apply_stop(state, md.close, float(spec["stop_loss"]))
    state = _cap_positions(state, score, config.MAX_POSITIONS)
    n = state.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(n > 0, state / np.maximum(n, 1), 0.0)
    return w


def run_one(spec: dict, ind: families.Indicators, rc: ReturnsCache, layout: dict,
            detail: bool = False) -> dict:
    md = ind.md
    target = weights_for(spec, ind)
    W = np.vstack([np.zeros((1, target.shape[1])), target[:-1]])     # executed at next open
    Wp = np.vstack([np.zeros((1, W.shape[1])), W[:-1]])               # position before today's open
    gross = (Wp * rc.on).sum(1) + (W * rc.id).sum(1) + (np.minimum(Wp, W) * rc.on * rc.id).sum(1)
    turnover = np.abs(W - Wp).sum(1)
    cost = turnover * config.COST_PER_SIDE
    invested = W.sum(1)
    cash = (1.0 - invested) * md.rf_daily if config.CASH_EARNS_RF else 0.0
    gross = gross + cash
    net = gross - cost
    entries = ((W > 0) & (Wp <= 0)).sum(1)

    o0, h0 = layout["oos_start"], layout["holdout_start"]
    e0 = layout["eval_start"]
    rf = md.rf_daily
    stress = {}
    for m in config.COST_STRESS_MULTS:
        x = (gross - m * cost)[o0:h0] - rf
        sd = x.std()
        stress[m] = float(x.mean() / sd * np.sqrt(config.TRADING_DAYS)) if sd > 0 else 0.0
    yrs = max((md.n_days - e0) / config.TRADING_DAYS, 1e-9)
    res = {
        "net": net.astype(np.float32),
        "n_trades": int(entries[e0:].sum()),
        "n_trades_oos": int(entries[o0:h0].sum()),
        "turnover_annual": float(turnover[e0:].sum() / yrs),
        "exposure": float(invested[e0:].mean()),
        "avg_positions": float((W[e0:] > 0).sum(1).mean()),
        "oos_sharpe_cost": stress,
        "cost_drag_annual": float(cost[e0:].sum() / yrs),
    }
    if detail:
        res["gross"] = gross.astype(np.float32)
        res["cost"] = cost.astype(np.float32)
        res["trades"] = trade_list(W, md, e0)
    return res


def trade_list(W: np.ndarray, md, start: int) -> np.ndarray:
    """Per-trade net returns (entry at open, exit at open, minus round-trip costs)."""
    held = W > 0
    out = []
    o = md.open
    D, S = held.shape
    for i in range(S):
        h = held[start:, i].astype(np.int8)
        if not h.any():
            continue
        d = np.diff(np.concatenate([[0], h, [0]]))
        ent = np.where(d == 1)[0] + start
        ext = np.where(d == -1)[0] + start
        for a, b in zip(ent, ext):
            b = min(b, D - 1)
            if np.isfinite(o[a, i]) and np.isfinite(o[b, i]) and o[a, i] > 0:
                out.append(o[b, i] / o[a, i] - 1.0 - 2 * config.COST_PER_SIDE)
    return np.asarray(out, dtype=float)


def _run_batch(specs, md, layout, detail):
    ind = families.Indicators(md)
    rc = ReturnsCache(md)
    out = []
    for s in specs:
        try:
            out.append(run_one(s, ind, rc, layout, detail))
        except Exception as exc:  # a broken spec must never crash the run
            out.append({"error": f"{type(exc).__name__}: {exc}"})
    return out


def run_many(specs: list, md, layout: dict, n_jobs=None, detail=False, progress=None) -> list:
    """Backtest many specs in parallel (joblib). Order of results == order of specs."""
    n_jobs = config.N_JOBS if n_jobs is None else n_jobs
    order = sorted(range(len(specs)), key=lambda i: (specs[i]["family"], str(specs[i]["params"])[:40]))
    bs = config.BATCH_SIZE
    batches = [order[i:i + bs] for i in range(0, len(order), bs)]
    results = [None] * len(specs)
    if len(specs) <= bs or n_jobs == 1:
        for b in batches:
            for idx, r in zip(b, _run_batch([specs[i] for i in b], md, layout, detail)):
                results[idx] = r
            if progress:
                progress(len(b))
        return results
    par = Parallel(n_jobs=n_jobs, return_as="generator", max_nbytes="1M")
    gen = par(delayed(_run_batch)([specs[i] for i in b], md, layout, detail) for b in batches)
    for b, res in zip(batches, gen):
        for idx, r in zip(b, res):
            results[idx] = r
        if progress:
            progress(len(b))
    return results


def benchmark_returns(md) -> np.ndarray:
    b = md.bench
    r = np.zeros_like(b, dtype=float)
    r[1:] = b[1:] / b[:-1] - 1.0
    return np.nan_to_num(r)


def equal_weight_returns(md) -> np.ndarray:
    """Buy-and-hold-style equal-weight universe (rebalanced daily), uses the same
    adjusted prices as the strategies: the fair apples-to-apples benchmark."""
    c = md.close
    prev = np.vstack([np.full((1, c.shape[1]), np.nan), c[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = c / prev - 1.0
    r = np.where(np.isfinite(r), np.clip(r, -0.6, 0.6), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        out = np.nanmean(r, axis=1)
    return np.nan_to_num(out)
