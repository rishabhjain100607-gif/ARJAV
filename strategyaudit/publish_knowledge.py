#!/usr/bin/env python3
"""
Builds published/strategyaudit_knowledge.json from the latest run in results/.

This small JSON file is the "published link" the n8n chatbot reads: headline
numbers, the survival funnel, why strategies failed, family scorecard, the
top-ranked strategies with their test results, costs and methodology.
Every value is copied from results/summary.json and results/strategies.csv.

    python publish_knowledge.py
"""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "published")


def r(x, d=4):
    try:
        return None if x is None or pd.isna(x) else round(float(x), d)
    except (TypeError, ValueError):
        return x


def main():
    s = json.load(open(os.path.join(RES, "summary.json")))
    t = pd.read_csv(os.path.join(RES, "strategies.csv"))
    k = s["kpis"]
    cols = ["rank", "id", "family", "description", "verdict", "oos_sharpe", "is_sharpe", "dsr", "fdr_discovery",
            "sharpe_1x", "sharpe_2x", "sharpe_3x", "oos_pos_windows", "n_trades_oos", "holdout_sharpe",
            "regime_bull", "regime_bear", "regime_sideways", "stability_ratio", "mc_prob_loss", "failed_tests"]
    top = t.sort_values("rank").head(15)[cols]
    best_sharpe = t.sort_values("oos_sharpe", ascending=False).head(5)[cols]
    fam = (t.groupby("family").agg(tested=("id", "size"), survivors=("survivor", "sum"),
                                   median_oos_sharpe=("oos_sharpe", "median"), best_oos_sharpe=("oos_sharpe", "max"))
           .reset_index())
    out = {
        "about": "StrategyAudit: a 4-agent system (Generator, Backtester, Skeptic, Judge) that tests whether trading "
                 "strategies are genuinely good or just lucky. Values below are from one real run; Sharpe ratios are "
                 "annualised and measured above the risk-free rate.",
        "data_source": s["data_source"], "run_timestamp": s["run_timestamp"], "universe": s["universe"],
        "benchmark": s["benchmark"], "date_range": s["date_range"],
        "data": {"stocks_used": s["data_volume"]["tickers"], "trading_days": s["data_volume"]["trading_days"],
                 "rows_of_data": k["rows_of_data"], "rows_lakh": r(k["rows_lakh"], 1),
                 "stocks_requested": s["data_report"]["requested"],
                 "dropped_low_history": len(s["data_report"]["dropped_low_coverage"]),
                 "failed_download": s["data_report"]["failed_download"]},
        "headline": {"strategies_tested": k["strategies_tested"], "backtests_run": k["backtests_run"],
                     "bar_evaluations": k["bar_evaluations"], "bar_evaluations_crore": r(k["bar_evaluations_crore"], 1),
                     "survivors": k["survivors"], "survival_rate_pct": r(k["survival_rate_pct"], 2),
                     "best_oos_sharpe": r(k["best_oos_sharpe"], 2), "best_oos_sharpe_id": k["best_oos_sharpe_id"],
                     "nifty50_oos_sharpe": r(k["benchmark_oos_sharpe"], 2),
                     "equal_weight_universe_oos_sharpe": r(k["equal_weight_oos_sharpe"], 2),
                     "probability_of_backtest_overfitting": r(k["pbo"], 3),
                     "luck_bar_expected_max_sharpe": r(k["expected_max_luck_sharpe"], 2),
                     "effective_independent_bets": s.get("why_fail", [""])[2].split("about ")[1].split(" ")[0]
                     if len(s.get("why_fail", [])) > 2 and "about " in s["why_fail"][2] else None,
                     "is_vs_oos_sharpe_correlation": r(k["is_oos_correlation"], 2),
                     "top10_negative_in_holdout": k.get("top10_holdout_negative"),
                     "walk_forward_test_years": k["wf_folds"]},
        "survival_funnel": s["funnel"],
        "failures_by_test": s["fail_counts"],
        "why_strategies_fail": s["why_fail"],
        "executive_summary": s["executive_summary"],
        "family_scorecard": [{k2: r(v) for k2, v in row.items()} for row in fam.to_dict("records")],
        "top_ranked_strategies": [{k2: r(v) for k2, v in row.items()} for row in top.to_dict("records")],
        "highest_oos_sharpe_strategies": [{k2: r(v) for k2, v in row.items()} for row in best_sharpe.to_dict("records")],
        "costs": s["costs"], "thresholds": s["thresholds"],
        "methodology": {
            "execution": "Signal at day-t close, trade at day-t+1 open; long-only, equal weight, max 20 positions; idle cash earns the risk-free rate.",
            "walk_forward": "3 years train, 1 year test, rolled forward 1 year at a time; final 252 days are a sealed holdout never used for selection.",
            "mandatory_tests": ["OOS Sharpe >= 0.5 and beat cash in >= 60% of test years",
                                "Deflated Sharpe Ratio >= 0.95 and Benjamini-Hochberg FDR discovery at 5%",
                                "Still beats cash at 2x transaction costs", "At least 100 out-of-sample trades"],
            "scored_tests": ["parameter stability (+/-15%)", "10,000-path block-bootstrap Monte Carlo",
                             "bull/bear/sideways regime split", "Probability of Backtest Overfitting (CSCV, 12,870 splits)"],
            "families": ["trend (MA crossover)", "mean reversion (RSI)", "breakout (Donchian)", "cross-sectional momentum",
                         "volatility squeeze", "MACD", "volume breakout", "AND/OR combos"],
        },
        "field_guide": {
            "scope": "StrategyAudit tests PORTFOLIO strategies that trade across all the stocks in the universe. It does not test or rate individual stocks, so never say a single stock passed or failed StrategyAudit.",
            "sharpe": "Sharpe ratios (oos_sharpe, is_sharpe, sharpe_1x/2x/3x, holdout_sharpe, regime_*) are annualised and measured above the risk-free rate. Higher is better.",
            "dsr": "dsr is the Deflated Sharpe Ratio PROBABILITY (0 to 1) that a strategy's Sharpe is genuinely above what luck would produce. It must be >= 0.95 to pass. It is NOT a Sharpe ratio and must not be compared with luck_bar_expected_max_sharpe.",
            "luck_bar_expected_max_sharpe": "A Sharpe LEVEL: the best Sharpe that pure luck is expected to produce when searching this many independent bets. Compare it with oos_sharpe, not with dsr.",
            "probability_of_backtest_overfitting": "Share of 12,870 data splits where the in-sample winner ranked below the median out of sample (0 = no overfitting, 0.5 = coin flip).",
            "mc_prob_loss": "Monte Carlo probability (0 to 1) of losing money over one year, from 10,000 bootstrap paths. Blank (null) means it was not computed for that strategy.",
            "holdout_sharpe": "Sharpe in the final sealed year that no agent used for selection.",
            "failed_tests": "Which mandatory tests the strategy failed: oos_sharpe, deflated_sharpe, cost_stress, min_activity.",
        },
        "limitations": ["Universe = current index members (survivorship bias)", "Nifty 50 (^NSEI) is a price index without dividends",
                        "Daily data only; no intraday, circuit limits or liquidity model", "Research tool, not investment advice"],
    }
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "strategyaudit_knowledge.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(f"wrote {path} ({os.path.getsize(path):,} bytes)")


if __name__ == "__main__":
    main()
