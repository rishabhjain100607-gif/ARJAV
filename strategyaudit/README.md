# StrategyAudit — Quant Validation Terminal

## 1. What this is (in 5 lines)

1. **StrategyAudit** answers one question for trading firms and funds: *"Is this trading strategy genuinely good, or just lucky?"*
2. A **Generator** agent invents thousands of trading strategies (as JSON recipes, never code).
3. A **Backtester** agent tests each one on years of NSE stock prices with realistic Indian trading costs.
4. A **Skeptic** agent attacks every strategy with statistical stress tests: walk-forward, deflated Sharpe, false-discovery rate, cost stress, Monte Carlo, regimes and overfitting probability.
5. A **Judge** agent keeps only the survivors, explains its verdicts in plain English and builds a dark "trading terminal" dashboard. Every number in it is computed by the run.

---

## 2. Install (one time, about 5 minutes)

1. Install **Python 3.10 or newer** from <https://www.python.org/downloads/>.
   On Windows, tick **"Add Python to PATH"** during install.
2. Unzip `strategyaudit.zip`, then open a terminal *inside* the `strategyaudit` folder:
   - **Windows:** open the folder, click the address bar, type `cmd`, press Enter.
   - **Mac:** right-click the folder, then choose *New Terminal at Folder*.
3. Run:

```
pip install -r requirements.txt
```

(If `pip` is not found, use `python -m pip install -r requirements.txt`. On Mac you may need `python3` instead of `python` everywhere below.)

---

## 3. Run it

**First, the demo.** It is offline, takes about 1 minute, and uses SIMULATED data:

```
python run.py --demo
```

**Then the real thing.** This uses real NSE data and needs internet. It takes about 5–10 minutes the first time and is faster after that, because prices are cached:

```
python run.py
```

Other options:

```
python run.py --quick                                   # Nifty 50, 800 strategies, 8 years (~2 min)
python run.py --strategies 5000 --years 10 --universe nifty200
python run.py --no-llm                                  # never call Claude even if a key is set
python run.py --refresh                                 # ignore the cache, re-download prices
python -m pytest -q tests                               # run the acceptance tests (~2 min)
```

Each stage prints a progress bar and a plain-English status line:
`[1/6] DATA → [2/6] GENERATOR → [3/6] BACKTESTER → [4/6] SKEPTIC → [5/6] JUDGE → [6/6] OUTPUTS`.

---

## 4. Where the results are

Everything goes into the `results/` folder:

| File | What it is |
|---|---|
| `results/dashboard.html` | **The dashboard.** Double-click it and it opens in Chrome, Edge, Firefox or Safari. It works offline. |
| `results/summary.json` | Every headline number from the run, in machine-readable form |
| `results/strategies.csv` | One row per strategy: every test result and every failure reason (opens in Excel) |
| `results/resume_pointer.txt` | Your auto-generated resume pointer plus 5 interview talking points, all filled with this run's numbers |

If the data is simulated, the dashboard shows a red **SIMULATED DATA** banner and the resume pointer says **NOT FOR RESUME USE**.

---

## 5. How to read each chart (one sentence each)

1. **Survival funnel** shows how many strategies were still alive after each test. Most die early.
2. **Overfitting cloud** plots each strategy's in-sample Sharpe (x) against its out-of-sample Sharpe (y). Dots far below the dashed y = x line looked great in the backtest and then collapsed.
3. **Sharpe distribution** compares in-sample and out-of-sample histograms. When the out-of-sample hill sits to the left, backtests flattered the strategies.
4. **Equity curves** show the growth of ₹1 for the top strategies vs the benchmark, on a log scale. Red bands mark more than 10% below the peak; the amber band is the sealed holdout year.
5. **Underwater chart** shows how far below its previous peak the best strategy (and Nifty) was on each day.
6. **Monthly heatmap** shows each month's net return for the best strategy. Red cells are losing months.
7. **Rolling 1-year Sharpe** shows whether the best strategy's edge is steady or comes in bursts.
8. **Monte Carlo fan** shows the range of 1-year outcomes from 10,000 reshuffled histories, with the probability of losing money annotated.
9. **Parameter heatmap** shows Sharpe for nearby parameter values. A smooth plateau is robust; a lone bright cell is luck.
10. **Cost stress** shows Sharpe at 1x, 2x and 3x trading costs. Survivors must still beat cash at 2x.
11. **Regime performance** shows Sharpe in bull, bear and sideways markets. Watch for strategies that only work in one.
12. **Family leaderboard** shows what share of each strategy family survived.
13. **Correlation matrix** shows whether the top strategies are really different bets. Values near 1 mean the same bet.
14. **Leaderboard table** lists the top 25 strategies with all key metrics. Click a column header to sort.
15. **PBO histogram** (bonus) shows, across 12,870 ways of splitting history, how often the in-sample winner landed below median out-of-sample.
16. **Selection decay** (bonus) compares, per family, the best backtest's Sharpe, the same strategy's later Sharpe, and an honest yearly re-selection.

---

## 6. Optional: let Claude write strategies and reports

Everything works without this. If you have an Anthropic API key:

- **Windows (cmd):** `set ANTHROPIC_API_KEY=sk-ant-...` then `python run.py`
- **Mac/Linux:** `export ANTHROPIC_API_KEY=sk-ant-...` then `python run.py`

With a key set:

- The Generator asks Claude for novel strategy specs. Each one is validated against the JSON schema, invalid ones are thrown away, and nothing Claude writes is ever executed.
- The Judge has Claude write the top-10 verdicts and the executive summary, using only the computed numbers.
- Calls are capped at 50 per run (`LLM_MAX_CALLS` in `config.py`).

Without a key, the run says *"deterministic mode"* and uses templates.

---

## 7. Troubleshooting

| What you see | What it means | Fix |
|---|---|---|
| `'python' is not recognized` | Python is not installed or not on PATH | Reinstall Python and tick **Add Python to PATH**, or try `py run.py` / `python3 run.py` |
| `A required package is missing` / `ModuleNotFoundError` | Requirements are not installed | `pip install -r requirements.txt` |
| `DATA PROBLEM: Could not download the Nifty 50 benchmark` | No internet, or Wi-Fi blocks Yahoo Finance | Check internet, try a phone hotspot, or run `python run.py --demo` |
| `could not download N: ...` | A few tickers failed (renamed or delisted) | Nothing to fix: they are skipped and listed. `--refresh` retries them |
| `dropped N with <80% history` | Recent listings (e.g. new IPOs) lack enough history | Expected. Use fewer `--years` to keep them |
| `SETTINGS PROBLEM: Not enough history` | `--years` is too small for walk-forward | Use `--years 6` or more |
| `OUT OF MEMORY` | Too many strategies for your RAM | `python run.py --strategies 2000` |
| Very slow run | Large universe/strategy count on a laptop | Use `--quick` first. The second run reuses cached prices |
| Dashboard looks blank | Charts draw as you scroll | Scroll down, or use Chrome/Edge/Firefox |
| `LLM mode: no ANTHROPIC_API_KEY set` | Normal. Claude is optional | Set the key (section 6) only if you want Claude |
| `API key was rejected` | Wrong or expired key | Fix the key, or run with `--no-llm` |

---

## 8. How to explain it in an interview (2-minute script)

> "Most backtests lie. If you try thousands of strategies, some will look brilliant purely by chance. So we built **StrategyAudit**, a 4-agent AI system that finds out which strategies are real.
>
> The **Generator** agent proposes thousands of strategies as JSON specs (trend, mean reversion, breakouts, momentum, MACD, volatility squeezes, volume breakouts) and AND/OR combinations of them. It can optionally use Claude for novel ideas, but every spec is schema-validated and never executed as code.
>
> The **Backtester** tests each one on about 10 years of NSE data with Indian costs: STT, exchange charges, GST, stamp duty and slippage. Signals use only data up to the close and trade at the next day's open, and we have a unit test proving there is no look-ahead.
>
> The **Skeptic** is the core. It uses walk-forward validation: 3 years to train, 1 year to test, rolled forward each year. It applies the **Deflated Sharpe Ratio** and a **Benjamini–Hochberg** false-discovery correction, because when you test thousands of strategies you must raise the bar for luck. It doubles and triples costs, nudges parameters by ±15% to see whether performance collapses, runs 10,000 Monte Carlo paths, splits results by bull, bear and sideways regimes, and measures the **Probability of Backtest Overfitting**. It also keeps the final year as a **sealed holdout** that no agent ever looks at.
>
> The **Judge** gives every strategy a SURVIVOR or REJECTED verdict with reasons, and builds the dashboard.
>
> *[Now read your numbers from `resume_pointer.txt`.]* Out of N strategies, only k% survived. In-sample Sharpe had a correlation of only c with out-of-sample Sharpe, and the best survivor's out-of-sample Sharpe was S vs Nifty's B. The lesson: **a good backtest is not evidence of a good strategy until it survives the skeptic.**"

---

## 9. Team split (3 people)

| Person | Owns | Must be able to explain |
|---|---|---|
| **A — Data** | `data/loader.py`, `data/universe.py`, `config.py` costs | Where prices come from (Yahoo Finance, jugaad-data fallback), caching, cleaning (coverage, gaps, bad prints), **survivorship bias**, how the Indian cost per side (~0.16%) is built up, why rows = tickers × days × 5 |
| **B — Agents** | `agents/generator.py`, `agents/backtester.py`, `agents/judge.py`, `agents/llm.py`, `strategies/` | The 4-agent design and what each agent's input and output is; JSON specs vs code (safety); the 8 families; **look-ahead prevention** (signal at close, trade next open); equal-weight cap of 20; how Claude is optional and capped |
| **C — Validation** | `agents/skeptic.py`, `analytics/`, `dashboard/` | Walk-forward windows and the sealed holdout; **Deflated Sharpe** (expected max Sharpe from luck, effective number of trials); **Benjamini–Hochberg FDR**; cost stress; parameter stability; block-bootstrap Monte Carlo; regime split; **PBO / CSCV**; how to read each chart |

All three should be able to say the headline result and the five talking points in `resume_pointer.txt`.

---

---

## n8n AI Agent workflow (class submission)

The `n8n/` folder has the **StrategyAudit Desk**, a 4-agent n8n workflow (`StrategyAudit_4Agent_workflow.json`):

- **Agents:** a Supervisor agent routes each chat message to a Research Analyst (ASK), a Market Data Agent (DO) or a Risk & Compliance agent.
- **What they use:** OpenAI, conversation memory and 3 tools (the published results file, live NSE prices, a calculator).
- **The published file:** `published/strategyaudit_knowledge.json`, built from `results/` by `python publish_knowledge.py`.

Setup steps and notes for the Word document are in `n8n/SETUP.md`.

## Assumptions and limitations

- **Costs (per side, delivery equity, defaults in `config.py`):** STT 0.1%, NSE transaction charge 0.00297%, SEBI fee 0.0001%, GST 18% on (brokerage + exchange + SEBI), stamp duty 0.015% on buys (averaged to 0.0075% per side), brokerage 0% (discount broker), slippage 0.05%. **Total `COST_PER_SIDE` ≈ 0.161%.** DP charges and market impact beyond slippage are not modelled.
- **Execution:** signal at day *t* close, trade at day *t+1* open. Long-only, equal weight, max 20 positions. Idle cash earns a 6.5% risk-free rate, and Sharpe is measured *above* that rate.
- **Survivorship bias:** the universe lists in `data/universe.py` are *current* index constituents. Companies that left the index are missing, so historical results may be optimistic.
- **Benchmark:** `^NSEI` is a *price* index (no dividends), while stock prices are dividend-adjusted. That flatters strategies by about 1–1.5% a year, so the dashboard also shows an equal-weight universe line as a like-for-like comparison.
- **Multiple testing:** the Deflated Sharpe Ratio deflates for the *effective* number of independent bets among all strategies tried. That count comes from the eigenvalues of their return-correlation matrix (Li–Ji), as López de Prado recommends for correlated trials. Set `DSR_TRIALS = "total"` in `config.py` for the strictest reading, which treats every strategy as independent. The dashboard reports both versions.
- **Selection:** survivors are chosen using walk-forward out-of-sample data. DSR and FDR correct for that search, and the final 252 trading days are a sealed holdout that is never used for selection.
- **Data:** daily bars only. Intraday paths, circuit limits, halts and liquidity are not modelled. Universe lists are best-effort snapshots, so edit `data/universe.py` to update them.
- **Past results do not predict future results. This is a research and validation tool, not investment advice.**

## Project structure

```
strategyaudit/
├── README.md            ← you are here
├── requirements.txt
├── run.py               ← the one command
├── config.py            ← every setting (costs, thresholds, sizes)
├── data/      loader.py (download/cache/clean/simulate), universe.py (stock lists)
├── agents/    generator.py, backtester.py, skeptic.py, judge.py, llm.py
├── strategies/ families.py (8 signal families), spec.py (JSON schema + validation)
├── analytics/ metrics.py, montecarlo.py (bootstrap, DSR, FDR, PBO)
├── dashboard/ build.py, template.html
├── tests/     test_smoke.py
├── n8n/       StrategyAudit_4Agent_workflow.json, SETUP.md
├── published/ strategyaudit_knowledge.json (the chatbot's published link)
├── publish_knowledge.py
└── results/   (created on run)
```
