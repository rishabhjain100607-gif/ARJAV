"""
SKEPTIC agent — tries to break every strategy.

Time is split like this (nothing is ever tuned on the data it is judged on):

  | warm-up | IS (first train window) | walk-forward test windows ... | HOLDOUT |
            <-- train 3y --> test 1y
                   <-- train 3y --> test 1y      (rolling, step 1y)

Mandatory tests (a strategy SURVIVES only if it passes all four):
  1 oos_sharpe      walk-forward out-of-sample Sharpe >= threshold AND it beat cash
                    in >= X% of test windows
  2 deflated_sharpe Deflated Sharpe Ratio >= 0.95 (corrects for the number of
                    strategies tried) AND Benjamini-Hochberg FDR discovery
  3 cost_stress     still beats cash out-of-sample at 2x transaction costs
  7 min_activity    at least MIN_TRADES out-of-sample trades
Scored tests (reported, used for ranking):
  4 parameter stability, 5 Monte Carlo, 6 regime split,
  plus run-level Probability of Backtest Overfitting (CSCV) and a sealed
  holdout year that no agent ever selects on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from agents import backtester, generator
from analytics import metrics, montecarlo
from strategies.spec import BASE_FAMILIES, describe

TD = config.TRADING_DAYS


class LayoutError(ValueError):
    pass


def make_layout(md) -> dict:
    D = md.n_days
    e0 = md.warmup
    train, test, step = (int(config.TRAIN_YEARS * TD), int(config.TEST_YEARS * TD),
                         int(config.STEP_YEARS * TD))
    hold = int(config.HOLDOUT_DAYS)
    hs = D - hold
    if hs - e0 < train + test:
        need = (train + test + hold) / TD
        raise LayoutError(
            f"Not enough history: walk-forward needs at least {need:.0f} years after warm-up "
            f"(have {(D - e0) / TD:.1f}). Use a larger --years value (6 or more)."
        )
    folds = []
    a = e0
    while a + train + int(0.5 * test) <= hs:
        ta, tb = a + train, min(a + train + test, hs)
        if tb - ta >= int(0.5 * test):
            folds.append({"train": (a, a + train), "test": (ta, tb)})
        a += step
    return {"eval_start": e0, "is_end": e0 + train, "oos_start": e0 + train,
            "holdout_start": hs, "end": D, "folds": folds}


def regimes(md) -> np.ndarray:
    """Label each day bull / bear / sideways from the benchmark's 200-day trend and
    volatility, using information up to the PREVIOUS day only."""
    b = pd.Series(md.bench)
    sma = b.rolling(config.REGIME_SMA, min_periods=config.REGIME_SMA).mean()
    slope = sma / sma.shift(20) - 1
    r = b.pct_change()
    vol = r.rolling(21).std()
    vol_med = vol.rolling(252, min_periods=60).median()
    band = config.REGIME_BAND
    bull = (b > sma * (1 + band)) & (slope > 0)
    bear = ((b < sma * (1 - band)) & (slope < 0)) | ((b < sma) & (vol > 1.5 * vol_med))
    lab = np.where(bull, "bull", np.where(bear, "bear", "sideways"))
    lab = pd.Series(lab).where(sma.notna(), "sideways").shift(1).fillna("sideways").values
    return lab


class Skeptic:
    def __init__(self, md, layout, log=print, progress_factory=None):
        self.md, self.L, self.log = md, layout, log
        self.progress_factory = progress_factory
        self.rf = md.rf_daily
        self.extra_backtests = 0

    # ------------------------------------------------------------------
    def evaluate(self, specs: list, results: list) -> dict:
        md, L, rf = self.md, self.L, self.rf
        N = len(specs)
        ok = np.array(["error" not in r for r in results])
        D = md.n_days
        R = np.zeros((N, D), dtype=np.float32)
        for i, r in enumerate(results):
            if ok[i]:
                R[i] = r["net"]
            else:
                R[i] = rf  # an errored spec behaves like cash: it can never pass
        E = R.astype(np.float64) - rf
        e0, ie, o0, h0 = L["eval_start"], L["is_end"], L["oos_start"], L["holdout_start"]

        is_sh = metrics.sharpe_rows(E[:, e0:ie])
        oos = E[:, o0:h0]
        oos_sh = metrics.sharpe_rows(oos)
        fold_train = np.column_stack([metrics.sharpe_rows(E[:, a:b]) for a, b in (f["train"] for f in L["folds"])])
        fold_test = np.column_stack([metrics.sharpe_rows(E[:, a:b]) for a, b in (f["test"] for f in L["folds"])])
        fold_test_ret = np.column_stack([E[:, a:b].sum(1) for a, b in (f["test"] for f in L["folds"])])
        pos_frac = (fold_test_ret > 0).mean(axis=1)

        self.log("   counting effectively independent trials (eigenvalues of the strategy correlation matrix) ...")
        n_eff = montecarlo.effective_trials(oos[ok])
        n_trials = n_eff if config.DSR_TRIALS == "effective" else N
        dsr, sr0_d, _ = montecarlo.deflated_sharpe(oos, n_trials=n_trials, variance=config.DSR_VARIANCE)
        dsr_strict, sr0_strict, _ = montecarlo.deflated_sharpe(oos, n_trials=N, variance="cross_sectional")
        pvals = montecarlo.psr_pvalues(oos)
        fdr = montecarlo.benjamini_hochberg(pvals, config.FDR_Q)

        stress = {m: np.array([r["oos_sharpe_cost"][m] if ok[i] else -9.0 for i, r in enumerate(results)])
                  for m in config.COST_STRESS_MULTS}
        n_tr_oos = np.array([r.get("n_trades_oos", 0) for r in results])
        n_tr = np.array([r.get("n_trades", 0) for r in results])

        t1 = ok & (oos_sh >= config.OOS_SHARPE_MIN) & (pos_frac >= config.OOS_POSITIVE_WINDOWS_MIN)
        t2 = ok & (dsr >= config.DSR_MIN) & fdr
        t3 = ok & (stress[config.COST_STRESS_MUST_PASS] > 0)
        t7 = ok & (n_tr_oos >= config.MIN_TRADES)
        survivor = t1 & t2 & t3 & t7

        hold_sh = metrics.sharpe_rows(E[:, h0:])
        lab = regimes(md)[o0:h0]
        reg = {}
        for g in ("bull", "bear", "sideways"):
            m = lab == g
            reg[g] = metrics.sharpe_rows(oos[:, m]) if m.sum() >= config.REGIME_MIN_DAYS else np.full(N, np.nan)
        reg_pos = sum(np.nan_to_num(reg[g], nan=-1) > 0 for g in reg)
        reg_avail = sum(~np.isnan(reg[g]) for g in reg)
        regime_dependent = (reg_pos <= 1) & (reg_avail >= 2)

        table = pd.DataFrame({
            "id": [s["id"] for s in specs], "family": [s["family"] for s in specs],
            "description": [describe(s) for s in specs], "source": [s.get("source", "sampler") for s in specs],
            "is_sharpe": is_sh, "oos_sharpe": oos_sh, "oos_pos_windows": pos_frac,
            "dsr": dsr, "dsr_strict": dsr_strict, "psr_pvalue": pvals, "fdr_discovery": fdr,
            "sharpe_1x": stress[1], "sharpe_2x": stress[2], "sharpe_3x": stress[3],
            "n_trades": n_tr, "n_trades_oos": n_tr_oos,
            "turnover_annual": [r.get("turnover_annual", np.nan) for r in results],
            "exposure": [r.get("exposure", np.nan) for r in results],
            "avg_positions": [r.get("avg_positions", np.nan) for r in results],
            "holdout_sharpe": hold_sh,
            "regime_bull": reg["bull"], "regime_bear": reg["bear"], "regime_sideways": reg["sideways"],
            "regime_dependent": regime_dependent,
            "pass_oos_sharpe": t1, "pass_deflated_sharpe": t2, "pass_cost_stress": t3,
            "pass_min_activity": t7, "survivor": survivor, "error": ~ok,
        })
        fails = []
        for i in range(N):
            f = []
            if not ok[i]:
                f.append("backtest_error")
            if not t1[i]:
                f.append("oos_sharpe")
            if not t2[i]:
                f.append("deflated_sharpe")
            if not t3[i]:
                f.append("cost_stress")
            if not t7[i]:
                f.append("min_activity")
            fails.append(";".join(f))
        table["failed_tests"] = fails

        # ---------------- scored tests on finalists
        finalists = self._finalists(table)
        self._stability(specs, table, finalists)
        self._monte_carlo(R, table, finalists)

        # ---------------- run-level overfitting diagnostics
        self.log("   computing Probability of Backtest Overfitting (12,870 CSCV splits) ...")
        sel = E[ok][:, e0:h0]
        pbo = montecarlo.pbo_cscv(sel)
        fam_pbo = {}
        for fam in BASE_FAMILIES + ["combo"]:
            m = (table["family"].values == fam) & ok
            if m.sum() >= 10:
                res = montecarlo.pbo_cscv(E[m][:, e0:h0])
                fam_pbo[fam] = None if res is None else res["pbo"]
        wfo = self._family_wfo(table, fold_train, E)

        funnel = [
            ("Strategies tested", int(N)),
            ("Passed walk-forward OOS Sharpe", int(t1.sum())),
            ("Passed deflated Sharpe + FDR", int((t1 & t2).sum())),
            ("Passed 2x cost stress", int((t1 & t2 & t3).sum())),
            ("Passed minimum activity", int((t1 & t2 & t3 & t7).sum())),
            ("SURVIVORS", int(survivor.sum())),
        ]
        fail_counts = {k: int((~v).sum()) for k, v in
                       {"oos_sharpe": t1, "deflated_sharpe": t2, "cost_stress": t3, "min_activity": t7}.items()}
        top_dec = is_sh >= np.nanpercentile(is_sh, 90) if N >= 10 else np.ones(N, bool)
        return {
            "table": table, "R": R, "layout": L, "funnel": funnel, "fail_counts": fail_counts,
            "dsr_sr0_annual": float(sr0_d * np.sqrt(TD)), "dsr_sr0_strict_annual": float(sr0_strict * np.sqrt(TD)),
            "n_trials_total": int(N), "n_trials_effective": float(n_eff), "dsr_trials_mode": config.DSR_TRIALS,
            "n_dsr_strict_pass": int((ok & (dsr_strict >= config.DSR_MIN)).sum()), "pbo": pbo, "family_pbo": fam_pbo,
            "family_wfo": wfo, "fold_test": fold_test, "fold_train": fold_train,
            "is_oos_corr": float(np.corrcoef(is_sh[ok], oos_sh[ok])[0, 1]) if ok.sum() > 2 else 0.0,
            "is_top_decile": {"is_sharpe_mean": float(is_sh[top_dec].mean()),
                              "oos_sharpe_mean": float(oos_sh[top_dec].mean())},
            "n_errors": int((~ok).sum()), "extra_backtests": self.extra_backtests,
            "regime_days": {g: int((lab == g).sum()) for g in ("bull", "bear", "sideways")},
        }

    # ------------------------------------------------------------------
    def _finalists(self, table) -> list:
        surv = table[table["survivor"]].sort_values("oos_sharpe", ascending=False)
        idx = list(surv.index[:config.STABILITY_MAX_CANDIDATES])
        if len(idx) < 10:   # also examine the best near-misses so the dashboard can explain them
            rest = table[~table["survivor"] & ~table["error"]].sort_values("oos_sharpe", ascending=False)
            idx += list(rest.index[:10 - len(idx)])
        return idx

    def _stability(self, specs, table, idx):
        table["stability_ratio"] = np.nan
        table["neighbour_median_sharpe"] = np.nan
        table["pass_stability"] = False
        if not idx:
            return
        nb_specs, owner = [], []
        for i in idx:
            for nb in generator.neighbours(specs[i], seed=i):
                nb_specs.append(nb)
                owner.append(i)
        if not nb_specs:
            return
        self.log(f"   parameter stability: {len(nb_specs)} neighbour backtests for {len(idx)} finalists")
        bar = self.progress_factory(len(nb_specs), "stability") if self.progress_factory else None
        res = backtester.run_many(nb_specs, self.md, self.L, progress=(bar.update if bar else None))
        if bar:
            bar.close()
        self.extra_backtests += len(nb_specs)
        o0, h0 = self.L["oos_start"], self.L["holdout_start"]
        by_owner = {}
        for i, r in zip(owner, res):
            if "error" in r:
                continue
            by_owner.setdefault(i, []).append(metrics.sharpe(r["net"][o0:h0], self.rf))
        for i, vals in by_owner.items():
            med = float(np.median(vals))
            orig = table.at[i, "oos_sharpe"]
            ratio = med / orig if orig > 0 else np.nan
            table.at[i, "neighbour_median_sharpe"] = med
            table.at[i, "stability_ratio"] = ratio
            table.at[i, "pass_stability"] = bool(orig > 0 and med >= config.STABILITY_MIN_RATIO * orig)

    def _monte_carlo(self, R, table, idx):
        for c in ("mc_prob_loss", "mc_p5_return", "mc_median_return", "mc_p95_max_dd"):
            table[c] = np.nan
        self.mc = {}
        if not idx:
            return
        prelim = table.loc[idx].copy()
        prelim["_k"] = prelim["oos_sharpe"].rank() + prelim["dsr"].rank() + prelim["stability_ratio"].fillna(0).rank()
        prelim = prelim.sort_values(["survivor", "_k"], ascending=False)
        chosen = list(prelim.index[:config.MC_MAX_STRATEGIES])
        o0, h0 = self.L["oos_start"], self.L["holdout_start"]
        self.log(f"   Monte Carlo: {config.MC_PATHS:,} block-bootstrap paths x {len(chosen)} strategies")
        for i in chosen:
            mc = montecarlo.block_bootstrap(R[i, o0:h0], seed=int(i))
            self.mc[i] = mc
            table.at[i, "mc_prob_loss"] = mc["prob_loss"]
            table.at[i, "mc_p5_return"] = mc["p5_return"]
            table.at[i, "mc_median_return"] = mc["median_return"]
            table.at[i, "mc_p95_max_dd"] = mc["p95_max_dd"]

    def _family_wfo(self, table, fold_train, E) -> dict:
        """Walk-forward optimisation per family: each year, pick the family member
        with the best TRAIN Sharpe, then record its next-year TEST returns."""
        out = {}
        fam = table["family"].values
        ok = ~table["error"].values
        for f in BASE_FAMILIES + ["combo", "ALL"]:
            m = ok & ((fam == f) if f != "ALL" else True)
            ids = np.where(m)[0]
            if len(ids) == 0:
                continue
            series, picks = [], []
            for k, fold in enumerate(self.L["folds"]):
                best = ids[np.argmax(fold_train[ids, k])]
                a, b = fold["test"]
                series.append(E[best, a:b])
                picks.append(table.at[best, "id"])
            s = np.concatenate(series)
            ib = ids[np.argmax(table["is_sharpe"].values[ids])]
            out[f] = {"wfo_oos_sharpe": metrics.sharpe(s), "picks": picks,
                      "is_best_is_sharpe": float(table.at[ib, "is_sharpe"]),
                      "is_best_oos_sharpe": float(table.at[ib, "oos_sharpe"]),
                      "n": int(len(ids)), "survivors": int(table["survivor"].values[ids].sum())}
        return out
