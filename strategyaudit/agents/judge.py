"""
JUDGE agent — final verdicts, ranking and plain-English reports.

* Verdict: SURVIVOR only if every mandatory Skeptic test passed; otherwise
  REJECTED with the list of failed tests.
* Survivors are ranked by a composite of OOS Sharpe, deflated Sharpe,
  parameter stability and Monte Carlo downside (weights in config.py).
* Reports are written by Claude when an API key exists (given ONLY the computed
  numbers, told never to add numbers), otherwise by clear templates.
* Every number in every sentence comes from this run.
"""
from __future__ import annotations

import json

import numpy as np

import config
from agents import backtester
from analytics import metrics
from strategies import families
from strategies.spec import FAMILY_LABELS


def _pct(x, d=0):
    return "n/a" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def _f(x, d=2):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def rank_strategies(table):
    t = table.copy()
    w = config.SCORE_WEIGHTS

    def r(col, ascending=True):
        return t[col].rank(pct=True, ascending=ascending).fillna(0.0)

    t["composite"] = (w["oos_sharpe"] * r("oos_sharpe") + w["dsr"] * r("dsr")
                      + w["stability"] * r("stability_ratio") + w["mc_downside"] * r("mc_prob_loss", ascending=False))
    t["verdict"] = np.where(t["survivor"], "SURVIVOR", "REJECTED")
    t["tests_passed"] = (t[["pass_oos_sharpe", "pass_deflated_sharpe", "pass_cost_stress", "pass_min_activity"]]
                         .astype(int).sum(axis=1))
    # survivors first; among the rejected, those that failed fewer mandatory tests rank higher
    t = t.sort_values(["survivor", "tests_passed", "composite", "oos_sharpe"], ascending=[False, False, False, False])
    t["rank"] = np.arange(1, len(t) + 1)
    return t


class Judge:
    def __init__(self, md, layout, specs, ev, llm=None, log=print):
        self.md, self.L, self.specs, self.ev, self.llm, self.log = md, layout, specs, ev, llm, log
        self.rf = md.rf_daily
        self.spec_by_id = {s["id"]: s for s in specs}
        self.bench = backtester.benchmark_returns(md)
        self.ew = backtester.equal_weight_returns(md)

    # ------------------------------------------------------------------
    def decide(self) -> dict:
        ev, md, L = self.ev, self.md, self.L
        ranked = rank_strategies(ev["table"])
        n_surv = int(ranked["survivor"].sum())
        top_rows = ranked.head(config.LEADERBOARD_ROWS)
        # detailed backtests (trade lists, gross vs net) for the leaderboard
        ind = families.Indicators(md)
        rc = backtester.ReturnsCache(md)
        details = {}
        o0, h0, e0 = L["oos_start"], L["holdout_start"], L["eval_start"]
        dates = md.dates
        for i, row in top_rows.iterrows():
            spec = self.specs[i]
            d = backtester.run_one(spec, ind, rc, L, detail=True)
            net = d["net"].astype(float)
            details[i] = {
                "oos": metrics.full_metrics(net[o0:h0], self.bench[o0:h0], dates[o0:h0], self.rf,
                                            trades=d["trades"], turnover=d["turnover_annual"],
                                            n_trades=d["n_trades_oos"]),
                "full": metrics.full_metrics(net[e0:], self.bench[e0:], dates[e0:], self.rf,
                                             trades=d["trades"], turnover=d["turnover_annual"],
                                             n_trades=d["n_trades"]),
                "gross_oos_cagr": metrics.cagr(d["gross"][o0:h0].astype(float)),
                "net_oos_cagr": metrics.cagr(net[o0:h0]),
                "cost_drag_annual": d["cost_drag_annual"],
            }
        best_idx = int(ranked.index[0])
        bench_oos = metrics.full_metrics(self.bench[o0:h0], self.bench[o0:h0], dates[o0:h0], self.rf)
        ew_oos = metrics.full_metrics(self.ew[o0:h0], self.bench[o0:h0], dates[o0:h0], self.rf)
        bench_hold = metrics.sharpe(self.bench[h0:], self.rf)
        narratives = {}
        top10 = list(ranked.index[:10])
        for i in top10:
            narratives[i] = self._narrative(ranked.loc[i], details.get(i), n_surv)
        llm_used = 0
        if self.llm is not None and self.llm.available:
            for i in top10:
                txt = self._llm_narrative(ranked.loc[i], details.get(i))
                if txt:
                    narratives[i] = txt
                    llm_used += 1
        why = self._why_fail(ranked)
        exec_summary = self._exec_summary(ranked, bench_oos, why)
        if self.llm is not None and self.llm.available:
            txt = self._llm_exec(ranked, bench_oos)
            if txt:
                exec_summary = txt
                llm_used += 1
        return {"ranked": ranked, "details": details, "best_idx": best_idx, "n_survivors": n_surv,
                "bench_oos": bench_oos, "ew_oos": ew_oos, "bench_holdout_sharpe": bench_hold,
                "narratives": narratives, "why_fail": why, "exec_summary": exec_summary,
                "llm_reports": llm_used}

    # ------------------------------------------------------------------ templates
    def _narrative(self, row, det, n_surv) -> str:
        k = len(self.L["folds"])
        wins = int(round(row["oos_pos_windows"] * k))
        parts = [f"{row['id']} — {row['description']} [{FAMILY_LABELS.get(row['family'], row['family'])}]. "
                 f"VERDICT: {row['verdict']}."]
        parts.append(f"Walk-forward out-of-sample Sharpe {_f(row['oos_sharpe'])} (vs in-sample {_f(row['is_sharpe'])}), "
                     f"beat cash in {wins} of {k} test years.")
        parts.append(f"Deflated Sharpe probability {_f(row['dsr'], 3)} after correcting for the "
                     f"{len(self.specs):,} strategies tried (~{self.ev['n_trials_effective']:,.0f} independent bets)"
                     + (" — a genuine discovery under FDR." if row["fdr_discovery"] else " — not significant after FDR."))
        parts.append(f"Sharpe at 1x/2x/3x costs: {_f(row['sharpe_1x'])} / {_f(row['sharpe_2x'])} / {_f(row['sharpe_3x'])}.")
        if np.isfinite(row.get("stability_ratio", np.nan)):
            parts.append(f"Neighbouring parameters keep {_pct(row['stability_ratio'])} of the Sharpe "
                         f"({'stable' if row['pass_stability'] else 'FRAGILE - likely a lucky spike'}).")
        if np.isfinite(row.get("mc_prob_loss", np.nan)):
            parts.append(f"Monte Carlo (10,000 paths): {_pct(row['mc_prob_loss'])} chance of a losing year, "
                         f"5th-percentile year {_pct(row['mc_p5_return'], 1)}, bad-case drawdown {_pct(row['mc_p95_max_dd'], 1)}.")
        regs = [(g, row[f"regime_{g}"]) for g in ("bull", "bear", "sideways")]
        parts.append("Regimes (Sharpe): " + ", ".join(f"{g} {_f(v)}" for g, v in regs)
                     + (" — works in only one regime." if row["regime_dependent"] else "."))
        parts.append(f"Sealed holdout year Sharpe: {_f(row['holdout_sharpe'])} (never used for selection).")
        if det:
            o = det["oos"]
            parts.append(f"OOS CAGR {_pct(o['cagr'], 1)} vs benchmark {_pct(o['bench_cagr'], 1)}, max drawdown {_pct(o['max_dd'], 1)}, "
                         f"beta {_f(o['beta'])}, {o.get('n_trades', 0)} trades, trading costs took {_pct(det['cost_drag_annual'], 2)} a year.")
        if row["verdict"] == "REJECTED":
            parts.append(f"Failed: {row['failed_tests'].replace(';', ', ')}.")
        return " ".join(parts)

    def _why_fail(self, ranked) -> dict:
        ev = self.ev
        N = len(ranked)
        fc = ev["fail_counts"]
        f = ev["funnel"]
        pbo = ev.get("pbo") or {}
        lines = []
        lines.append(f"{fc['oos_sharpe']:,} of {N:,} strategies ({fc['oos_sharpe'] / N:.0%}) did not hold up out of sample "
                     f"(OOS Sharpe below {config.OOS_SHARPE_MIN} or beat cash in fewer than "
                     f"{config.OOS_POSITIVE_WINDOWS_MIN:.0%} of test years).")
        c = ev["is_oos_corr"]
        strength = "barely predicts" if c < 0.3 else "only partly predicts" if c < 0.7 else "predicts"
        a, b = ev["is_top_decile"]["is_sharpe_mean"], ev["is_top_decile"]["oos_sharpe_mean"]
        lines.append(f"In-sample Sharpe {strength} out-of-sample Sharpe: correlation {c:.2f}. "
                     f"The top 10% by in-sample Sharpe averaged {a:.2f} in-sample and {b:.2f} out of sample"
                     + (" - the backtest flattered them." if b < a else
                        " - out-of-sample markets were kinder than the in-sample years, so raw Sharpe alone proves little."))
        lines.append(f"The {N:,} strategies amount to about {ev['n_trials_effective']:,.0f} statistically independent bets; "
                     f"searching that many, pure luck is expected to produce a best Sharpe of about {ev['dsr_sr0_annual']:.2f}. "
                     f"{fc['deflated_sharpe']:,} strategies ({fc['deflated_sharpe'] / N:.0%}) could not clear the "
                     f"deflated-Sharpe / FDR bar. (Under the strictest reading - every strategy independent - the luck bar "
                     f"would be {ev['dsr_sr0_strict_annual']:.2f} and {ev['n_dsr_strict_pass']:,} would pass the DSR.)")
        lines.append(f"{fc['cost_stress']:,} strategies ({fc['cost_stress'] / N:.0%}) could not beat cash once transaction "
                     f"costs were doubled to {2 * config.COST_PER_SIDE:.2%} per side; "
                     f"{fc['min_activity']:,} traded too rarely (< {config.MIN_TRADES} OOS trades) to be judged.")
        if pbo:
            lines.append(f"Probability of Backtest Overfitting across {pbo['n_splits']:,} CSCV splits: {pbo['pbo']:.0%} — "
                         f"the in-sample winner finished below the median out of sample that often.")
        lines.append(f"Net result: {f[-1][1]:,} survivors out of {N:,} ({f[-1][1] / N:.2%}).")
        return {"lines": lines, "fail_counts": fc}

    def _exec_summary(self, ranked, bench_oos, why) -> str:
        N = len(ranked)
        ns = int(ranked["survivor"].sum())
        best = ranked.iloc[0]
        src = self.md.data_source
        s = (f"StrategyAudit tested {N:,} strategies on {self.md.n_stocks} stocks ({src} data). "
             f"{ns:,} survived every mandatory test ({ns / N:.2%}). ")
        if ns:
            s += (f"The top survivor, {best['id']} ({best['description']}), has a walk-forward out-of-sample Sharpe of "
                  f"{best['oos_sharpe']:.2f} versus {bench_oos['sharpe']:.2f} for the benchmark over the same period, "
                  f"and a sealed-holdout Sharpe of {best['holdout_sharpe']:.2f}. ")
        else:
            s += (f"No strategy survived. The closest candidate, {best['id']} ({best['description']}), reached an OOS Sharpe of "
                  f"{best['oos_sharpe']:.2f} but failed: {best['failed_tests'].replace(';', ', ')}. ")
        s += why["lines"][1] + " " + why["lines"][2]
        return s

    # ------------------------------------------------------------------ LLM
    def _facts(self, row, det):
        keys = ["id", "description", "family", "verdict", "is_sharpe", "oos_sharpe", "oos_pos_windows", "dsr",
                "fdr_discovery", "sharpe_1x", "sharpe_2x", "sharpe_3x", "stability_ratio", "mc_prob_loss",
                "mc_p5_return", "mc_p95_max_dd", "regime_bull", "regime_bear", "regime_sideways",
                "regime_dependent", "holdout_sharpe", "failed_tests", "n_trades_oos"]
        d = {}
        for k in keys:
            v = row.get(k)
            if isinstance(v, (np.floating, float)):
                v = None if not np.isfinite(v) else round(float(v), 3)
            elif isinstance(v, (np.bool_, bool)):
                v = bool(v)
            elif isinstance(v, np.integer):
                v = int(v)
            d[k] = v
        if det:
            d["oos_metrics"] = {k: (round(v, 3) if isinstance(v, float) and np.isfinite(v) else None)
                                for k, v in det["oos"].items() if isinstance(v, (int, float))}
        d["strategies_tried"] = len(self.specs)
        d["data_source"] = self.md.data_source
        return d

    def _llm_narrative(self, row, det):
        system = ("You are the Judge agent of a strategy-validation system. Write for a finance student. "
                  "Use ONLY the numbers in the JSON you are given; never invent, round differently or add numbers. "
                  "No investment advice. 90-130 words, plain text, no markdown.")
        prompt = ("Write a verdict report for this strategy: what it does, whether it is genuinely good or likely "
                  "luck, and its main risks.\n" + json.dumps(self._facts(row, det)))
        return self.llm.ask(system, prompt, max_tokens=2000)

    def _llm_exec(self, ranked, bench_oos):
        ev = self.ev
        facts = {"funnel": ev["funnel"], "fail_counts": ev["fail_counts"], "pbo": (ev.get("pbo") or {}).get("pbo"),
                 "is_oos_corr": round(ev["is_oos_corr"], 3), "expected_max_luck_sharpe": round(ev["dsr_sr0_annual"], 3),
                 "benchmark_oos_sharpe": round(bench_oos["sharpe"], 3), "data_source": self.md.data_source,
                 "top": [self._facts(ranked.iloc[i], None) for i in range(min(3, len(ranked)))]}
        system = ("You are the Judge agent. Write a 150-200 word executive summary for a trading-firm audience. "
                  "Use ONLY numbers present in the JSON. If data_source is SIMULATED say so. No investment advice. "
                  "Plain text, no markdown.")
        return self.llm.ask(system, json.dumps(facts, default=str), max_tokens=2500)


# ====================================================================== resume pointer
def _rows_text(vol):
    if vol["rows_crore"] >= 1:
        return f"{vol['rows_crore']:.2f} crore rows"
    return f"{vol['rows_lakh']:.1f} lakh rows"


def resume_pointer(summary: dict) -> str:
    sim = summary["data_source"] == "SIMULATED"
    k = summary["kpis"]
    vol = summary["data_volume"]
    N = k["strategies_tested"]
    S = k["best_oos_sharpe"]
    B = k["benchmark_oos_sharpe"]
    yrs = k["eval_years"]
    src = "SIMULATED" if sim else "NSE"
    bn = "Nifty 50" if not sim else summary.get("benchmark", "benchmark")
    lines = []
    if sim:
        lines.append("NOT FOR RESUME USE — simulated data. Run  python run.py  on real NSE data to get real numbers.")
        lines.append("")
    lines.append("RESUME POINTER (spec template, numbers computed by this run):")
    if k["survivors"]:
        tail = (f"{k['survival_rate_pct']:.2f}% survived out-of-sample, with best OOS Sharpe {S:.2f} vs. {bn} {B:.2f}.")
    else:
        tail = (f"0% survived out-of-sample: even the best (OOS Sharpe {S:.2f} vs. {bn} {B:.2f}) "
                f"failed the luck-adjusted bar.")
    lines.append(
        f"Built StrategyAudit, a 4-agent AI system (generator, backtester, skeptic, judge) that autonomously generated "
        f"and stress-tested {N:,} trading strategies over {_rows_text(vol)} of {src} data; using walk-forward validation, "
        f"deflated-Sharpe correction and cost stress tests, " + tail
    )
    lines.append("")
    lines.append("RESUME POINTER (enhanced version, same run):")
    if k["survivors"]:
        tail = (f"only {k['survivors']:,} ({k['survival_rate_pct']:.2f}%) survived walk-forward, deflated-Sharpe/FDR and "
                f"2x-cost stress tests; best survivor OOS Sharpe {S:.2f} vs. {bn} {B:.2f}.")
    else:
        tail = (f"walk-forward, deflated-Sharpe/FDR and 2x-cost stress tests rejected all {N:,}: even the best "
                f"(OOS Sharpe {S:.2f} vs. {bn} {B:.2f}) could not beat the luck bar, and "
                f"{k['top10_holdout_negative']} of the top 10 lost money in a sealed holdout year.")
    lines.append(
        f"Built StrategyAudit, a 4-agent AI system (generator, backtester, skeptic, judge) that ran "
        f"{k['bar_evaluations_crore']:,.0f} crore bar-evaluations across {N:,} trading strategies on {vol['tickers']} {src} "
        f"stocks ({yrs:.0f} yrs, Indian transaction costs); " + tail
    )
    lines.append("")
    lines.append("INTERVIEW TALKING POINTS (this run's numbers):")
    for i, t in enumerate(summary["talking_points"], 1):
        lines.append(f"{i}. {t}")
    lines.append("")
    lines.append(f"Run: {summary['run_timestamp']}, data {summary['date_range']['eval_start']} to "
                 f"{summary['date_range']['end']}, universe {summary['universe']}. Reproduce with: python run.py "
                 f"--universe {summary['universe']} --years {yrs:.0f} --strategies {N} --as-of {summary['date_range']['end']}"
                 if not sim else "Reproduce with: python run.py --demo")
    if sim:
        lines.append("")
        lines.append("NOT FOR RESUME USE — simulated data.")
    return "\n".join(lines)


def talking_points(summary: dict, ev: dict) -> list:
    k = summary["kpis"]
    fc = ev["fail_counts"]
    N = k["strategies_tested"]
    pbo = ev.get("pbo") or {}
    t = []
    t.append("Look-ahead bias: every signal uses data up to day t and trades at the next day's open; a unit test "
             "corrupts all future prices and proves past signals never change. The Backtester charges overnight "
             "gaps to the old position and intraday moves to the new one.")
    c = ev['is_oos_corr']
    a, b = ev['is_top_decile']['is_sharpe_mean'], ev['is_top_decile']['oos_sharpe_mean']
    t.append(f"Overfitting: in-sample vs out-of-sample Sharpe correlation was {c:.2f} (the top in-sample decile averaged "
             f"{a:.2f} in-sample and {b:.2f} out-of-sample)"
             + (f"; PBO across {pbo['n_splits']:,} CSCV splits was {pbo['pbo']:.0%}" if pbo else "")
             + f"; in the sealed holdout year {k['top10_holdout_negative']} of the top 10 candidates had a negative Sharpe.")
    t.append(f"Multiple testing: {N:,} strategies were about {ev['n_trials_effective']:,.0f} independent bets (eigenvalue count), "
             f"so luck alone produces a best Sharpe near {ev['dsr_sr0_annual']:.2f}; "
             f"{fc['deflated_sharpe']:,} strategies ({fc['deflated_sharpe'] / max(N, 1):.0%}) failed the Deflated Sharpe "
             f"Ratio / Benjamini-Hochberg FDR test.")
    t.append(f"Transaction costs: modelled Indian costs of {config.COST_PER_SIDE:.3%} per side (STT, exchange, SEBI, GST, "
             f"stamp duty, 5 bps slippage); at 2x costs {fc['cost_stress']:,} strategies stopped beating cash.")
    t.append(f"Regime dependence: market days were split into bull/bear/sideways by Nifty's 200-day trend and volatility; "
             f"{k['regime_dependent_finalists']} of {k['finalists']} finalists worked in only one regime.")
    return t
