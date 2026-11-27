"""
StrategyAudit — every setting lives here.

You never need to edit code elsewhere. Change a number here, save, and re-run.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "data" / "cache"
RESULTS_DIR = ROOT / "results"

# ---------------------------------------------------------------- run size
UNIVERSE = "nifty100"          # nifty50 | nifty100 | nifty200
YEARS = 10                     # years of history that are EVALUATED (warm-up is extra)
WARMUP_DAYS = 260              # extra history downloaded so 250-day indicators are ready
N_STRATEGIES = 5000            # default number of strategies the Generator proposes
MAX_STRATEGIES = 50000         # hard ceiling
SEED = 42                      # makes every run reproducible
N_JOBS = -1                    # CPU cores for parallel backtests (-1 = all)
BATCH_SIZE = 40                # strategies per parallel task

# presets used by the command-line flags
QUICK = {"universe": "nifty50", "strategies": 800, "years": 8}
DEMO = {"stocks": 100, "strategies": 1500, "years": 10}

# ---------------------------------------------------------------- data
BENCHMARK = "^NSEI"            # Nifty 50 price index (Yahoo Finance)
CACHE_MAX_AGE_DAYS = 7         # cached prices older than this are re-downloaded
MIN_COVERAGE = 0.80            # drop tickers with less than 80% of trading days
MAX_FFILL_DAYS = 3             # forward-fill gaps of at most 3 days
BAD_PRINT_THRESHOLD = 0.50     # |daily move| above 50% with no split = bad print
DOWNLOAD_RETRIES = 2

# ---------------------------------------------------------------- portfolio
MAX_POSITIONS = 20             # equal weight across at most this many stocks
RISK_FREE_RATE = 0.065         # annual, India 91-day T-bill approx. Sharpe uses returns ABOVE this
CASH_EARNS_RF = True           # idle cash earns the risk-free rate (like a liquid fund)
TRADING_DAYS = 252

# ---------------------------------------------------------------- Indian transaction costs
# Fractions of traded value, PER SIDE (one buy OR one sell). Delivery (CNC) equity,
# discount broker. Edit to match your broker. Sources: NSE/SEBI published schedules.
BROKERAGE = 0.0000             # zero-brokerage delivery; set 0.0003 for a 3 bps broker
STT = 0.0010                   # Securities Transaction Tax 0.1% on buy and on sell (delivery)
EXCHANGE_TXN = 0.0000297       # NSE transaction charge 0.00297%
SEBI_FEE = 0.000001            # Rs 10 per crore
GST_RATE = 0.18                # GST on (brokerage + exchange + SEBI fee)
STAMP_DUTY_BUY = 0.00015       # 0.015% on the BUY side only (averaged across both sides below)
SLIPPAGE = 0.0005              # 5 bps per side for bid-ask spread / price impact

COST_BREAKDOWN = {
    "brokerage": BROKERAGE,
    "stt": STT,
    "exchange_txn": EXCHANGE_TXN,
    "sebi_fee": SEBI_FEE,
    "gst": GST_RATE * (BROKERAGE + EXCHANGE_TXN + SEBI_FEE),
    "stamp_duty": STAMP_DUTY_BUY / 2.0,
    "slippage": SLIPPAGE,
}
COST_PER_SIDE = sum(COST_BREAKDOWN.values())   # about 0.161% per side with the defaults

# ---------------------------------------------------------------- walk-forward
TRAIN_YEARS = 3
TEST_YEARS = 1
STEP_YEARS = 1
HOLDOUT_DAYS = 252             # final year is a sealed "vault": no agent ever selects on it

# ---------------------------------------------------------------- Skeptic thresholds
OOS_SHARPE_MIN = 0.50          # test 1: walk-forward out-of-sample Sharpe (annualised, above risk-free)
OOS_POSITIVE_WINDOWS_MIN = 0.60  # test 1: share of test windows that must beat cash
DSR_MIN = 0.95                 # test 2: deflated Sharpe ratio probability
# How many trials the DSR deflates for. "effective" = the number of statistically
# independent bets among ALL strategies tried (Li-Ji eigenvalue count over their
# return correlations, as Lopez de Prado recommends for correlated trials).
# "total" = every strategy counted as independent (much stricter).
DSR_TRIALS = "effective"
DSR_VARIANCE = "null"          # "null" (luck-only Sharpe spread) or "cross_sectional"
FDR_Q = 0.05                   # test 2: Benjamini-Hochberg false discovery rate
COST_STRESS_MULTS = (1, 2, 3)  # test 3: cost multipliers evaluated
COST_STRESS_MUST_PASS = 2      # test 3: must still beat cash at this cost multiple
MIN_TRADES = 100               # test 7: minimum out-of-sample trades
STABILITY_PERTURB = (0.85, 1.15)  # test 4: parameters nudged by +/-15%
STABILITY_MIN_RATIO = 0.60     # test 4: neighbour median Sharpe >= 60% of original
STABILITY_MAX_CANDIDATES = 300 # test 4 runs on at most this many finalists
STABILITY_MAX_NEIGHBOURS = 6
MC_PATHS = 10000               # test 5: bootstrap paths
MC_BLOCK = 10                  # test 5: block length (days)
MC_HORIZON = 252               # test 5: 1-year horizon
MC_MAX_STRATEGIES = 25         # test 5 runs on at most this many finalists
REGIME_SMA = 200               # test 6: Nifty 200-day trend
REGIME_BAND = 0.02             # test 6: +/-2% band around the 200-day average = sideways
REGIME_MIN_DAYS = 40           # test 6: ignore a regime with fewer days than this
PBO_BLOCKS = 16                # CSCV probability of backtest overfitting (16 -> 12,870 splits)
MANDATORY_TESTS = ("oos_sharpe", "deflated_sharpe", "cost_stress", "min_activity")

# ---------------------------------------------------------------- Judge composite score weights
SCORE_WEIGHTS = {"oos_sharpe": 0.40, "dsr": 0.25, "stability": 0.20, "mc_downside": 0.15}

# ---------------------------------------------------------------- optional LLM (Claude)
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "").strip()
LLM_MODEL = "claude-opus-5-5"
LLM_MAX_CALLS = 50             # hard cap on API calls per run (cost control)
LLM_GENERATOR_CALLS = 4        # calls used by the Generator for novel specs
LLM_SPECS_PER_CALL = 25

# ---------------------------------------------------------------- dashboard
MAX_PLOT_POINTS = 1500         # long series are downsampled for smooth plotting
LEADERBOARD_ROWS = 25
TOP_N_CHARTS = 5
