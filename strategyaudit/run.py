#!/usr/bin/env python3
"""
StrategyAudit — is this trading strategy genuinely good, or just lucky?

    python run.py                 # full run, real NSE data (default nifty100, 5,000 strategies, 10 years)
    python run.py --demo          # fast run on SIMULATED data (offline, for testing)
    python run.py --quick         # small universe, fewer strategies (a few minutes)
    python run.py --strategies 5000 --years 10 --universe nifty200

Results: results/dashboard.html (open in any browser), summary.json,
strategies.csv, resume_pointer.txt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import config  # noqa: E402

BANNER = r"""
  ____  _             _                     _             _ _ _
 / ___|| |_ _ __ __ _| |_ ___  __ _ _   _  / \  _   _  __| (_) |_
 \___ \| __| '__/ _` | __/ _ \/ _` | | | |/ _ \| | | |/ _` | | __|
  ___) | |_| | | (_| | ||  __/ (_| | |_| / ___ \ |_| | (_| | | |_
 |____/ \__|_|  \__,_|\__\___|\__, |\__, /_/   \_\__,_|\__,_|_|\__|
                              |___/ |___/   QUANT VALIDATION TERMINAL
"""

SIM_BANNER = """
 ################################################################
 #   SIMULATED DATA MODE - results are NOT real market results   #
 #   Use for testing only.  NOT FOR RESUME USE.                  #
 ################################################################
"""


def say(msg=""):
    print(msg, flush=True)


def stage(n, total, title, detail=""):
    say(f"\n[{n}/{total}] {title}" + (f" - {detail}" if detail else ""))


def make_bar(total, desc):
    try:
        from tqdm import tqdm
        return tqdm(total=total, desc=f"   {desc}", unit="strat", ncols=88, leave=True)
    except Exception:
        class _Bar:
            def update(self, n=1):
                pass

            def close(self):
                pass
        return _Bar()


def _clean(o):
    """Make numpy/pandas values JSON-safe."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# ====================================================================== pipeline
def pipeline(md, n_strategies: int, universe_label: str, out_dir=None, use_llm=True,
             build_dashboard=True, n_jobs=None, seed=config.SEED, quiet=False, run_meta=None):
    """Run all four agents on a MarketData object. Returns the summary dict."""
    from agents import backtester, generator, judge as judge_mod, skeptic as skeptic_mod
    from agents.llm import LLM
    from data.loader import data_volume

    log = (lambda *a, **k: None) if quiet else say
    bar_factory = None if quiet else make_bar
    out_dir = out_dir or config.RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()
    timings = {}
    TOTAL = 6

    vol = data_volume(md)
    layout = skeptic_mod.make_layout(md)
    llm = LLM(enabled=use_llm, log=log)

    # ---------------------------------------------------------- 2. generator
    if not quiet:
        stage(2, TOTAL, "GENERATOR agent", "proposing strategy specs (JSON, never code)")
        log(f"   LLM mode: {llm.status}")
    t0 = time.time()
    spec_universe = "simulated" if md.data_source == "SIMULATED" else universe_label
    specs, gen_report = generator.generate(n_strategies, spec_universe, seed=seed, llm=llm, log=log)
    timings["generator"] = time.time() - t0
    log(f"   {len(specs):,} unique specs across 8 families "
        f"({gen_report['duplicates_removed']} duplicates removed)")

    # ---------------------------------------------------------- 3. backtester
    if not quiet:
        stage(3, TOTAL, "BACKTESTER agent", f"{len(specs):,} strategies x {md.n_stocks} stocks x "
              f"{md.n_days:,} days, with Indian costs ({config.COST_PER_SIDE:.3%}/side)")
    t0 = time.time()
    bar = bar_factory(len(specs), "backtesting") if bar_factory else None
    results = backtester.run_many(specs, md, layout, n_jobs=n_jobs, progress=(bar.update if bar else None))
    if bar:
        bar.close()
    timings["backtester"] = time.time() - t0
    n_err = sum(1 for r in results if "error" in r)
    log(f"   done in {timings['backtester']:.0f}s" + (f" ({n_err} specs errored and were rejected)" if n_err else ""))

    # ---------------------------------------------------------- 4. skeptic
    if not quiet:
        stage(4, TOTAL, "SKEPTIC agent", "walk-forward, deflated Sharpe + FDR, cost stress, stability, "
              "Monte Carlo, regimes, PBO")
    t0 = time.time()
    sk = skeptic_mod.Skeptic(md, layout, log=log, progress_factory=bar_factory)
    ev = sk.evaluate(specs, results)
    ev["mc"] = sk.mc
    timings["skeptic"] = time.time() - t0
    for name, cnt in ev["funnel"]:
        log(f"   {name:<34} {cnt:>8,}")

    # ---------------------------------------------------------- 5. judge
    if not quiet:
        stage(5, TOTAL, "JUDGE agent", "verdicts, ranking, reports")
    t0 = time.time()
    jd = judge_mod.Judge(md, layout, specs, ev, llm=llm, log=log)
    verdict = jd.decide()
    ranked = verdict["ranked"]
    best_i = verdict["best_idx"]
    if best_i not in ev["mc"]:   # the dashboard's Monte Carlo fan always shows the top-ranked strategy
        from analytics.montecarlo import block_bootstrap
        mc = block_bootstrap(ev["R"][best_i, layout["oos_start"]:layout["holdout_start"]], seed=int(best_i))
        ev["mc"][best_i] = mc
        for col, key in (("mc_prob_loss", "prob_loss"), ("mc_p5_return", "p5_return"),
                         ("mc_median_return", "median_return"), ("mc_p95_max_dd", "p95_max_dd")):
            ranked.at[best_i, col] = mc[key]
    # parameter heatmap around the best strategy
    heat = None
    g = generator.grid_variants(specs[best_i])
    if g:
        cell_specs = [(k, s) for k, s in g["cells"].items() if s is not None]
        res = backtester.run_many([s for _, s in cell_specs], md, layout, n_jobs=n_jobs)
        Z = np.full((len(g["ys"]), len(g["xs"])), np.nan)
        from analytics.metrics import sharpe
        o0, h0 = layout["oos_start"], layout["holdout_start"]
        for (i, j), r in zip([k for k, _ in cell_specs], res):
            if "error" not in r:
                Z[j, i] = sharpe(r["net"][o0:h0], md.rf_daily)
        heat = {"family": g["family"], "px": g["px"], "py": g["py"], "xs": g["xs"], "ys": g["ys"], "z": Z.tolist()}
        ev["extra_backtests"] += len(cell_specs)
    ev["extra_backtests"] += len(verdict["details"])
    timings["judge"] = time.time() - t0
    log(f"   {verdict['n_survivors']:,} SURVIVORS, {len(ranked) - verdict['n_survivors']:,} REJECTED"
        + (f"; Claude wrote {verdict['llm_reports']} reports" if verdict["llm_reports"] else "; reports from templates"))

    # ---------------------------------------------------------- summary
    N = len(specs)
    n_backtests = N + ev["extra_backtests"]
    bar_evals = n_backtests * md.n_stocks * md.n_days
    best = ranked.loc[best_i]
    bdet = verdict["details"].get(best_i, {})
    surv = ranked[ranked["survivor"]]
    fin_idx = [i for i in ranked.index if np.isfinite(ranked.at[i, "stability_ratio"])]
    kpis = {
        "strategies_tested": N,
        "rows_of_data": vol["rows"], "rows_crore": vol["rows_crore"], "rows_lakh": vol["rows_lakh"],
        "backtests_run": int(n_backtests),
        "bar_evaluations": int(bar_evals), "bar_evaluations_crore": bar_evals / 1e7,
        "survivors": int(verdict["n_survivors"]),
        "survival_rate_pct": 100.0 * verdict["n_survivors"] / max(N, 1),
        "best_is_survivor": bool(best["survivor"]),
        "best_id": best["id"], "best_description": best["description"],
        # best OOS Sharpe = highest among survivors; if none survived, highest among all strategies
        "best_oos_sharpe": float((surv if len(surv) else ranked)["oos_sharpe"].max()),
        "best_oos_sharpe_id": str((surv if len(surv) else ranked).sort_values("oos_sharpe").iloc[-1]["id"]),
        "top_ranked_oos_sharpe": float(best["oos_sharpe"]),
        "top10_holdout_negative": int((ranked.head(10)["holdout_sharpe"] < 0).sum()),
        "benchmark_oos_sharpe": float(verdict["bench_oos"]["sharpe"]),
        "benchmark_oos_cagr": float(verdict["bench_oos"]["cagr"]),
        "equal_weight_oos_sharpe": float(verdict["ew_oos"]["sharpe"]),
        "best_oos_cagr": float(bdet.get("oos", {}).get("cagr", np.nan)),
        "best_vs_benchmark_cagr_diff": float(bdet.get("oos", {}).get("excess_cagr_vs_bench", np.nan)),
        "best_holdout_sharpe": float(best["holdout_sharpe"]),
        "benchmark_holdout_sharpe": float(verdict["bench_holdout_sharpe"]),
        "survivor_median_holdout_sharpe": float(surv["holdout_sharpe"].median()) if len(surv) else None,
        "pbo": (ev.get("pbo") or {}).get("pbo"),
        "expected_max_luck_sharpe": ev["dsr_sr0_annual"],
        "is_oos_correlation": ev["is_oos_corr"],
        "eval_years": (md.n_days - md.warmup) / config.TRADING_DAYS,
        "wf_folds": len(layout["folds"]),
        "finalists": len(fin_idx),
        "regime_dependent_finalists": int(ranked.loc[fin_idx, "regime_dependent"].sum()) if fin_idx else 0,
    }
    d = md.dates
    summary = {
        "project": "StrategyAudit", "data_source": md.data_source,
        "run_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "universe": universe_label, "benchmark": md.bench_name,
        "date_range": {"start": vol["start"], "end": vol["end"], "eval_start": vol["eval_start"],
                       "is": [str(d[layout["eval_start"]].date()), str(d[layout["is_end"] - 1].date())],
                       "oos": [str(d[layout["oos_start"]].date()), str(d[layout["holdout_start"] - 1].date())],
                       "holdout": [str(d[layout["holdout_start"]].date()), str(d[-1].date())]},
        "data_volume": vol, "data_report": md.report, "kpis": kpis, "funnel": ev["funnel"],
        "fail_counts": ev["fail_counts"], "generator": gen_report,
        "llm": {"status": llm.status, "calls": llm.calls, "max_calls": llm.max_calls, "errors": llm.errors[:10]},
        "costs": {"cost_per_side": config.COST_PER_SIDE, "breakdown": config.COST_BREAKDOWN,
                  "risk_free_rate": md.rf_annual, "max_positions": config.MAX_POSITIONS},
        "thresholds": {"oos_sharpe_min": config.OOS_SHARPE_MIN, "oos_positive_windows_min": config.OOS_POSITIVE_WINDOWS_MIN,
                       "dsr_min": config.DSR_MIN, "fdr_q": config.FDR_Q, "cost_stress_must_pass": config.COST_STRESS_MUST_PASS,
                       "min_trades": config.MIN_TRADES, "stability_min_ratio": config.STABILITY_MIN_RATIO,
                       "mc_paths": config.MC_PATHS, "mc_block": config.MC_BLOCK},
        "family_wfo": ev["family_wfo"], "family_pbo": ev["family_pbo"],
        "why_fail": verdict["why_fail"]["lines"], "executive_summary": verdict["exec_summary"],
        "timings_sec": {k: round(v, 1) for k, v in timings.items()},
    }
    summary["talking_points"] = judge_mod.talking_points(summary, ev)
    summary["resume_pointer"] = judge_mod.resume_pointer(summary)
    summary["timings_sec"]["total"] = round(time.time() - t_start, 1)
    if run_meta:
        summary["run_meta"] = run_meta

    # ---------------------------------------------------------- 6. outputs
    if not quiet:
        stage(6, TOTAL, "OUTPUTS", "summary.json, strategies.csv, resume_pointer.txt, dashboard.html")
    cols = [c for c in ranked.columns if not c.startswith("_")]
    ranked[cols].to_csv(os.path.join(out_dir, "strategies.csv"), index=False, float_format="%.4f")
    with open(os.path.join(out_dir, "resume_pointer.txt"), "w", encoding="utf-8") as fh:
        fh.write(summary["resume_pointer"] + "\n")
    if build_dashboard:
        from dashboard.build import build_dashboard as _build
        path = _build(md, layout, specs, ev, verdict, summary, heat, out_dir)
        summary["dashboard"] = os.path.relpath(path, config.ROOT) if str(path).startswith(str(config.ROOT)) else str(path)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(_clean(summary), fh, indent=2)
    summary["_ranked"] = ranked
    summary["_ev"] = ev
    return summary


# ====================================================================== CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="StrategyAudit - is this strategy genuinely good, or just lucky?")
    ap.add_argument("--demo", action="store_true", help="fast run on SIMULATED data (offline)")
    ap.add_argument("--quick", action="store_true", help="small universe and fewer strategies")
    ap.add_argument("--strategies", type=int, help="number of strategies to generate (max 50,000)")
    ap.add_argument("--years", type=int, help="years of history to evaluate (min 6)")
    ap.add_argument("--universe", choices=["nifty50", "nifty100", "nifty200"], help="stock universe")
    ap.add_argument("--no-llm", action="store_true", help="never call the Claude API, even if a key is set")
    ap.add_argument("--jobs", type=int, default=None, help="CPU cores to use (default: all)")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--refresh", action="store_true", help="ignore the price cache and re-download")
    ap.add_argument("--as-of", dest="as_of", help="use data up to this date only (YYYY-MM-DD) - makes a run reproducible")
    ap.add_argument("--sim-kind", choices=["regime", "noise", "trend"], default="regime", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    say(BANNER)
    t_all = time.time()
    try:
        from data import loader
    except ImportError as exc:
        say(f"\nA required package is missing ({exc.name}).\nFix: run   pip install -r requirements.txt\n")
        return 2

    universe = args.universe or (config.QUICK["universe"] if args.quick else config.UNIVERSE)
    years = args.years or (config.DEMO["years"] if args.demo else config.QUICK["years"] if args.quick else config.YEARS)
    n = args.strategies or (config.DEMO["strategies"] if args.demo else config.QUICK["strategies"] if args.quick
                            else config.N_STRATEGIES)
    if n > config.MAX_STRATEGIES:
        say(f"   --strategies capped at {config.MAX_STRATEGIES:,}")
        n = config.MAX_STRATEGIES
    if years < 6:
        say("   --years must be at least 6 (3 train + 1 test + 1 holdout + warm-up). Using 6.")
        years = 6

    stage(1, 6, "DATA", "simulated prices (demo)" if args.demo else f"{universe}, {years} years, Yahoo Finance + cache")
    try:
        if args.demo:
            say(SIM_BANNER)
            md = loader.simulate(n_stocks=config.DEMO["stocks"], years=years, seed=args.seed, kind=args.sim_kind)
            label = "simulated"
        else:
            if args.refresh:
                try:
                    (config.CACHE_DIR / "_index.json").unlink()
                except FileNotFoundError:
                    pass
            t0 = time.time()
            as_of = None
            if args.as_of:
                from datetime import date as _date
                try:
                    as_of = _date.fromisoformat(args.as_of)
                except ValueError:
                    say("\nSETTINGS PROBLEM: --as-of must look like 2026-11-27\n")
                    return 4
            md = loader.load_real(universe, years, log=say, as_of=as_of)
            label = universe
            rep = md.report
            say(f"   loaded {rep['used']} of {rep['requested']} tickers in {time.time() - t0:.0f}s "
                f"(sources: {rep['sources']})")
            if rep["failed_download"]:
                say(f"   could not download {len(rep['failed_download'])}: {', '.join(rep['failed_download'][:12])}"
                    + (" ..." if len(rep["failed_download"]) > 12 else ""))
            if rep["dropped_low_coverage"]:
                say(f"   dropped {len(rep['dropped_low_coverage'])} with <{config.MIN_COVERAGE:.0%} history: "
                    + ", ".join(s for s, _ in rep["dropped_low_coverage"][:12])
                    + (" ..." if len(rep["dropped_low_coverage"]) > 12 else ""))
        vol = loader.data_volume(md)
        say(f"   {vol['tickers']} stocks, {vol['start']} -> {vol['end']}, {vol['trading_days']:,} trading days, "
            f"{vol['rows']:,} rows ({vol['rows_crore']:.3f} crore)")
        summary = pipeline(md, n, label, use_llm=not args.no_llm, n_jobs=args.jobs, seed=args.seed,
                           run_meta={"argv": sys.argv[1:], "mode": "demo" if args.demo else "quick" if args.quick else "full"})
    except loader.DataError as exc:
        say(f"\nDATA PROBLEM: {exc}\n")
        return 3
    except Exception as exc:  # last-resort plain-English message
        from agents.skeptic import LayoutError
        if isinstance(exc, LayoutError):
            say(f"\nSETTINGS PROBLEM: {exc}\n")
            return 4
        if isinstance(exc, MemoryError):
            say("\nOUT OF MEMORY: try fewer strategies, e.g.  python run.py --strategies 2000\n")
            return 5
        raise

    k = summary["kpis"]
    say("\n" + "=" * 72)
    if md.data_source == "SIMULATED":
        say("  DATA SOURCE: SIMULATED  -  NOT FOR RESUME USE")
    say(f"  Strategies tested        {k['strategies_tested']:>12,}")
    say(f"  Rows of data             {k['rows_of_data']:>12,}  ({k['rows_crore']:.3f} crore)")
    say(f"  Bar-evaluations          {k['bar_evaluations']:>12,}  ({k['bar_evaluations_crore']:,.1f} crore)")
    say(f"  Survivors                {k['survivors']:>12,}  ({k['survival_rate_pct']:.2f}%)")
    say(f"  Best OOS Sharpe          {k['best_oos_sharpe']:>12.2f}  ({k['best_oos_sharpe_id']}"
        f"{'' if k['survivors'] else ', REJECTED'})")
    say(f"  Benchmark OOS Sharpe     {k['benchmark_oos_sharpe']:>12.2f}")
    if k.get("pbo") is not None:
        say(f"  Prob. of backtest overfit{k['pbo'] * 100:>11.1f}%")
    say("=" * 72)
    say(f"\n  Dashboard : {config.RESULTS_DIR / 'dashboard.html'}")
    say(f"  Summary   : {config.RESULTS_DIR / 'summary.json'}")
    say(f"  Table     : {config.RESULTS_DIR / 'strategies.csv'}")
    say(f"  Resume    : {config.RESULTS_DIR / 'resume_pointer.txt'}")
    say(f"\n  Finished in {time.time() - t_all:.0f}s. Open dashboard.html in your browser.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
