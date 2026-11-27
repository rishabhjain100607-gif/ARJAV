"""
Data layer: download (yfinance -> jugaad-data fallback), cache (parquet), clean,
or simulate (demo mode / tests).

Everything downstream consumes a MarketData object: aligned numpy arrays of
shape (days, stocks) plus the benchmark series.
"""
from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

import config
from data.universe import get_universe, yahoo_symbol

warnings.filterwarnings("ignore")
for _name in ("yfinance", "peewee", "urllib3"):
    logging.getLogger(_name).setLevel(logging.CRITICAL)


class DataError(RuntimeError):
    """Raised with a plain-English message when data cannot be obtained."""


@dataclass
class MarketData:
    dates: pd.DatetimeIndex
    tickers: list
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    bench: np.ndarray              # benchmark close, aligned to dates
    warmup: int                    # leading days used only to warm indicators up
    data_source: str               # "REAL" or "SIMULATED"
    bench_name: str = "Nifty 50"
    rf_annual: float = config.RISK_FREE_RATE
    report: dict = field(default_factory=dict)

    @property
    def n_days(self) -> int:
        return len(self.dates)

    @property
    def n_stocks(self) -> int:
        return len(self.tickers)

    @property
    def rf_daily(self) -> float:
        return (1.0 + self.rf_annual) ** (1.0 / config.TRADING_DAYS) - 1.0


# ============================================================== caching helpers
def _index_path():
    return config.CACHE_DIR / "_index.json"


def _read_index() -> dict:
    try:
        return json.loads(_index_path().read_text())
    except Exception:
        return {}


def _write_index(idx: dict) -> None:
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _index_path().write_text(json.dumps(idx, indent=1, sort_keys=True))


def _cache_file(sym: str):
    safe = sym.replace("^", "IDX_").replace("&", "_and_")
    return config.CACHE_DIR / f"{safe}.parquet"


def _cache_fresh(entry: dict, start: date) -> bool:
    try:
        dl = datetime.fromisoformat(entry["downloaded"]).date()
        st = date.fromisoformat(entry["start"])
    except Exception:
        return False
    return (date.today() - dl).days <= config.CACHE_MAX_AGE_DAYS and st <= start + timedelta(days=7)


# ============================================================== downloaders
def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    cols = {c: str(c).strip().title().replace(" ", "") for c in df.columns}
    df = df.rename(columns=cols)
    if "StockSplits" in df.columns:
        df = df.rename(columns={"StockSplits": "Splits"})
    for c in ("Open", "High", "Low", "Close", "Volume"):
        if c not in df.columns:
            df[c] = np.nan
    if "Splits" not in df.columns:
        df["Splits"] = 0.0
    df = df[["Open", "High", "Low", "Close", "Volume", "Splits"]].astype(float)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def _yf_download_many(symbols: list, start: date) -> dict:
    """Batch download from Yahoo Finance. Returns {symbol: DataFrame} for successes."""
    import yfinance as yf

    out = {}
    if not symbols:
        return out
    ysyms = [yahoo_symbol(s) for s in symbols]
    for attempt in range(config.DOWNLOAD_RETRIES + 1):
        pending = [s for s in symbols if s not in out]
        if not pending:
            break
        try:
            raw = yf.download(
                [yahoo_symbol(s) for s in pending], start=start.isoformat(),
                auto_adjust=True, actions=True, group_by="ticker",
                progress=False, threads=True,
            )
        except Exception:
            raw = None
        if raw is None or len(raw) == 0:
            continue
        for s in pending:
            ys = yahoo_symbol(s)
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if ys not in raw.columns.get_level_values(0):
                        continue
                    df = raw[ys]
                else:
                    df = raw
                df = _normalise(df).dropna(subset=["Close"])
                if len(df) > 20:
                    out[s] = df
            except Exception:
                continue
    del ysyms
    return out


def _jugaad_download(symbol: str, start: date) -> pd.DataFrame | None:
    """Fallback: NSE bhavcopy history via jugaad-data. Prices are NOT split-adjusted."""
    if symbol.startswith("^"):
        return None
    try:
        from jugaad_data.nse import stock_df
    except Exception:
        return None
    try:
        df = stock_df(symbol=symbol, from_date=start, to_date=date.today(), series="EQ")
        if df is None or len(df) == 0:
            return None
        df = df.rename(columns={"DATE": "Date", "OPEN": "Open", "HIGH": "High",
                                "LOW": "Low", "CLOSE": "Close", "VOLUME": "Volume"})
        df = df.set_index("Date")
        return _normalise(df).dropna(subset=["Close"])
    except Exception:
        return None


def fetch_prices(symbols: list, start: date, log=print) -> tuple[dict, list, dict]:
    """Return ({symbol: df}, failed_symbols, source_counts) using cache first."""
    idx = _read_index()
    have, need = {}, []
    for s in symbols:
        e = idx.get(s)
        f = _cache_file(s)
        if e and _cache_fresh(e, start) and f.exists():
            if e.get("failed"):
                continue  # recently failed; skip without hammering the server
            try:
                have[s] = pd.read_parquet(f)
                continue
            except Exception:
                pass
        need.append(s)
    sources = {"cache": len(have), "yfinance": 0, "jugaad": 0}
    failed_now = []
    if need:
        log(f"   downloading {len(need)} series from Yahoo Finance (cached: {len(have)}) ...")
        got = _yf_download_many(need, start)
        sources["yfinance"] = len(got)
        for s in need:
            df = got.get(s)
            if df is None:
                df = _jugaad_download(s, start)
                if df is not None:
                    sources["jugaad"] += 1
            if df is None:
                failed_now.append(s)
                idx[s] = {"downloaded": datetime.now().isoformat(), "start": start.isoformat(), "failed": True}
                continue
            have[s] = df
            try:
                config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
                df.to_parquet(_cache_file(s))
                idx[s] = {"downloaded": datetime.now().isoformat(), "start": start.isoformat()}
            except Exception:
                pass
        _write_index(idx)
    failed = [s for s in symbols if s not in have]
    return have, failed, sources


# ============================================================== cleaning
def _clean_panel(frames: dict, calendar: pd.DatetimeIndex, eval_start: int, log=print):
    """Align, drop low-coverage tickers, remove bad prints, forward-fill small gaps."""
    kept, dropped_cov, bad_prints = [], [], []
    panels = {k: [] for k in ("Open", "High", "Low", "Close", "Volume")}
    for sym, df in frames.items():
        df = df.reindex(calendar)
        cov = df["Close"].iloc[eval_start:].notna().mean()
        if cov < config.MIN_COVERAGE:
            dropped_cov.append((sym, round(float(cov), 3)))
            continue
        close = df["Close"]
        ret = close / close.ffill().shift(1) - 1.0
        splits = df["Splits"].fillna(0.0)
        near_split = (splits.rolling(5, center=True, min_periods=1).max() > 0)
        bad = (ret.abs() > config.BAD_PRINT_THRESHOLD) & ~near_split
        # a bad print spikes then reverts: blank the spike day only
        for d in df.index[bad.fillna(False).values]:
            prev = close.ffill().shift(1).loc[d]
            nxt_i = df.index.get_loc(d) + 1
            if nxt_i < len(df):
                nxt = close.iloc[nxt_i]
                if np.isfinite(nxt) and np.isfinite(prev) and abs(nxt / prev - 1) < config.BAD_PRINT_THRESHOLD / 2:
                    bad_prints.append({"ticker": sym, "date": str(d.date()), "move": round(float(ret.loc[d]), 3)})
                    df.loc[d, ["Open", "High", "Low", "Close"]] = np.nan
        df[["Open", "High", "Low", "Close"]] = df[["Open", "High", "Low", "Close"]].ffill(limit=config.MAX_FFILL_DAYS)
        df["Volume"] = df["Volume"].fillna(0.0)
        for c in ("Open", "High", "Low"):
            df[c] = df[c].fillna(df["Close"])
        df["High"] = np.fmax(df["High"], np.fmax(df["Open"], df["Close"]))
        df["Low"] = np.fmin(df["Low"], np.fmin(df["Open"], df["Close"]))
        kept.append(sym)
        for c in panels:
            panels[c].append(df[c].values)
    if bad_prints:
        log(f"   removed {len(bad_prints)} bad price print(s) (moves >50% with no split)")
    arrays = {c: (np.column_stack(v) if v else np.empty((len(calendar), 0))) for c, v in panels.items()}
    return kept, arrays, dropped_cov, bad_prints


# ============================================================== public API
def load_real(universe: str, years: int, log=print, as_of: date | None = None) -> MarketData:
    symbols = get_universe(universe)
    total_days = int(years * config.TRADING_DAYS + config.WARMUP_DAYS)
    end = as_of or date.today()
    start = end - timedelta(days=int(total_days * 365.25 / config.TRADING_DAYS) + 30)

    bench_frames, bench_failed, _ = fetch_prices([config.BENCHMARK], start, log)
    if config.BENCHMARK in bench_failed:
        raise DataError(
            "Could not download the Nifty 50 benchmark (^NSEI) from Yahoo Finance.\n"
            "  - Check your internet connection (open finance.yahoo.com in a browser).\n"
            "  - If you are on office/college Wi-Fi, a firewall may block it; try a phone hotspot.\n"
            "  - Or run the offline demo:  python run.py --demo"
        )
    bench = bench_frames[config.BENCHMARK]
    calendar = bench.index[bench["Close"].notna()]
    calendar = calendar[calendar <= pd.Timestamp(end)]
    if len(calendar) > total_days:
        calendar = calendar[-total_days:]
    warmup = min(config.WARMUP_DAYS, max(0, len(calendar) - 3 * config.TRADING_DAYS))

    frames, failed, sources = fetch_prices(symbols, start, log)
    if not frames:
        raise DataError(
            "None of the stocks could be downloaded. Check your internet connection, "
            "or run  python run.py --demo  to test the system offline."
        )
    kept, arr, dropped_cov, bad_prints = _clean_panel(frames, calendar, warmup, log)
    if len(kept) < 10:
        raise DataError(f"Only {len(kept)} stocks had enough history - need at least 10. "
                        "Try a smaller --years value or a bigger --universe.")
    bclose = bench["Close"].reindex(calendar).ffill().bfill().values
    md = MarketData(
        dates=pd.DatetimeIndex(calendar), tickers=kept,
        open=arr["Open"], high=arr["High"], low=arr["Low"], close=arr["Close"],
        volume=arr["Volume"], bench=bclose.astype(float), warmup=warmup,
        data_source="REAL", bench_name="Nifty 50",
    )
    md.report = {
        "universe": universe, "requested": len(symbols), "downloaded": len(frames),
        "failed_download": failed, "dropped_low_coverage": dropped_cov,
        "bad_prints": bad_prints, "sources": sources, "used": len(kept),
    }
    return md


def simulate(n_stocks: int = 100, years: int = 10, seed: int = 7, kind: str = "regime",
             rf_annual: float | None = None) -> MarketData:
    """
    Simulated OHLCV panel.
      kind="regime": geometric random walk with a market factor, regime-switching
                     volatility (calm / turbulent Markov chain) and a mild persistent
                     stock-level drift. Used by --demo.
      kind="noise" : pure zero-drift random walk, no factor, no signal. Used by tests.
      kind="trend" : each stock's drift follows a persistent random process, so
                     trend-following has a REAL edge. Used by the injected-signal test.
    """
    rng = np.random.default_rng(seed)
    D = int(years * config.TRADING_DAYS + config.WARMUP_DAYS)
    S = int(n_stocks)
    dt = 1.0 / config.TRADING_DAYS
    if kind == "noise":
        vol = rng.uniform(0.20, 0.35, S)
        r = rng.standard_normal((D, S)) * vol * np.sqrt(dt) - 0.5 * vol ** 2 * dt
        mkt = r.mean(axis=1)
    elif kind == "trend":
        vol = rng.uniform(0.20, 0.30, S)
        phi = 1.0 - 1.0 / 120.0
        sd_mu = 0.60
        mu = np.zeros((D, S))
        mu[0] = rng.standard_normal(S) * sd_mu
        eps = rng.standard_normal((D, S)) * sd_mu * np.sqrt(1 - phi ** 2)
        for t in range(1, D):
            mu[t] = phi * mu[t - 1] + eps[t]
        r = mu * dt + rng.standard_normal((D, S)) * vol * np.sqrt(dt) - 0.5 * vol ** 2 * dt
        mkt = r.mean(axis=1)
    else:
        # two-state Markov regime: 0 calm, 1 turbulent
        p_stay = np.array([0.985, 0.95])
        state = np.zeros(D, dtype=int)
        for t in range(1, D):
            state[t] = state[t - 1] if rng.random() < p_stay[state[t - 1]] else 1 - state[t - 1]
        vol_mult = np.where(state == 1, 2.2, 0.85)
        mkt_mu = np.where(state == 1, -0.20, 0.20)
        mkt = (mkt_mu * dt + rng.standard_normal(D) * 0.15 * vol_mult * np.sqrt(dt))
        beta = rng.uniform(0.6, 1.4, S)
        idio = rng.uniform(0.15, 0.35, S)
        alpha = rng.normal(0.0, 0.03, S)
        # mild persistent stock-specific drift (half-life ~4 months): gives trend
        # rules a small REAL edge, so the demo shows both survivors and failures
        phi = 1.0 - 1.0 / 170.0
        mu = np.zeros((D, S))
        mu[0] = rng.standard_normal(S) * 0.60
        eps = rng.standard_normal((D, S)) * 0.60 * np.sqrt(1 - phi ** 2)
        for t in range(1, D):
            mu[t] = phi * mu[t - 1] + eps[t]
        r = (alpha * dt + mu * dt + np.outer(mkt, beta)
             + rng.standard_normal((D, S)) * idio * np.sqrt(dt) * vol_mult[:, None])
    r = np.clip(r, -0.35, 0.35)
    p0 = rng.uniform(100, 2500, S)
    close = p0 * np.exp(np.cumsum(r, axis=0))
    gap = rng.standard_normal((D, S)) * 0.003
    prev = np.vstack([p0[None, :], close[:-1]])
    open_ = prev * np.exp(gap)
    rng_hi = np.abs(rng.standard_normal((D, S))) * 0.006
    rng_lo = np.abs(rng.standard_normal((D, S))) * 0.006
    high = np.maximum(open_, close) * (1 + rng_hi)
    low = np.minimum(open_, close) * (1 - rng_lo)
    base_vol = rng.uniform(2e5, 5e6, S)
    volume = base_vol * np.exp(rng.standard_normal((D, S)) * 0.4 + np.abs(r) * 25)
    bench = 10000.0 * np.exp(np.cumsum(mkt))
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=D)
    md = MarketData(
        dates=dates, tickers=[f"SIM{i:03d}" for i in range(S)],
        open=open_, high=high, low=low, close=close, volume=volume, bench=bench,
        warmup=config.WARMUP_DAYS, data_source="SIMULATED", bench_name="Simulated index",
        rf_annual=config.RISK_FREE_RATE if rf_annual is None else rf_annual,
    )
    md.report = {"universe": f"simulated-{kind}", "requested": S, "downloaded": S,
                 "failed_download": [], "dropped_low_coverage": [], "bad_prints": [],
                 "sources": {"simulated": S}, "used": S}
    return md


def data_volume(md: MarketData) -> dict:
    """Rows of data = tickers x trading days x 5 OHLCV fields (+ benchmark)."""
    rows = md.n_stocks * md.n_days * 5 + md.n_days
    return {"tickers": md.n_stocks, "trading_days": md.n_days,
            "start": str(md.dates[0].date()), "end": str(md.dates[-1].date()),
            "eval_start": str(md.dates[md.warmup].date()),
            "rows": int(rows), "rows_crore": rows / 1e7, "rows_lakh": rows / 1e5}
