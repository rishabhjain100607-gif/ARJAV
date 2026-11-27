"""
StrategyAudit acceptance tests.   Run:  python -m pytest -q tests

1. no look-ahead (corrupting the future never changes past decisions)
2. costs reduce returns (net < gross)
3. pure random noise -> (almost) zero survivors (the Skeptic works)
4. injected true signal -> the system finds it
5. LLM/JSON specs are validated, junk is rejected, nothing is executed
6. dashboard renders and its KPI numbers match summary.json
7. price cache round-trip and freshness rule
"""
import json
import os
import re
import sys
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from agents import backtester, generator, skeptic  # noqa: E402
from data import loader  # noqa: E402
from strategies import families  # noqa: E402
from strategies.spec import SpecError, validate_spec  # noqa: E402

REPRESENTATIVE = [
    {"family": "trend", "params": {"fast": 10, "slow": 50, "type": "ema"}},
    {"family": "trend", "params": {"fast": 20, "slow": 100, "type": "sma"}},
    {"family": "meanrev", "params": {"rsi_n": 3, "entry": 20, "exit": 60, "filter": "sma200"}},
    {"family": "breakout", "params": {"entry_n": 55, "exit_n": 20}},
    {"family": "momentum", "params": {"lookback": 63, "skip": 5, "rebalance_days": 21}},
    {"family": "squeeze", "params": {"bb_n": 20, "k": 2.0, "squeeze_lookback": 120, "squeeze_pct": 0.2}},
    {"family": "macd", "params": {"fast": 12, "slow": 26, "signal": 9, "zero_filter": True}},
    {"family": "volbreak", "params": {"n": 40, "exit_n": 20, "vol_n": 20, "vol_mult": 2.0}},
    {"family": "combo", "params": {"op": "and",
                                   "a": {"family": "trend", "params": {"fast": 20, "slow": 100, "type": "ema"}},
                                   "b": {"family": "momentum", "params": {"lookback": 126, "skip": 0, "rebalance_days": 10}}}},
]


def _spec(d, **kw):
    s = {"id": "T", "universe": "simulated", "rebalance": "daily", "stop_loss": None, **d, **kw}
    return validate_spec(s)


@pytest.fixture(scope="module")
def md_small():
    return loader.simulate(n_stocks=30, years=7, seed=11, kind="regime")


def _corrupt_after(md, t, seed=0):
    rng = np.random.default_rng(seed)
    m2 = loader.MarketData(**{k: getattr(md, k) for k in
                              ("dates", "tickers", "open", "high", "low", "close", "volume", "bench",
                               "warmup", "data_source", "bench_name", "rf_annual")})
    for f in ("open", "high", "low", "close", "volume"):
        a = getattr(md, f).copy()
        a[t + 1:] = a[t + 1:] * rng.uniform(0.3, 3.0, size=a[t + 1:].shape)
        setattr(m2, f, a)
    m2.bench = md.bench.copy()
    m2.bench[t + 1:] *= 2.0
    return m2


# ---------------------------------------------------------------------- 1
@pytest.mark.parametrize("spec", REPRESENTATIVE + [dict(REPRESENTATIVE[0], stop_loss=0.08),
                                                   dict(REPRESENTATIVE[3], rebalance="weekly")])
def test_no_lookahead(md_small, spec):
    s = _spec(spec)
    w_full = backtester.weights_for(s, families.Indicators(md_small))
    for t in (400, 800, 1200):
        m2 = _corrupt_after(md_small, t, seed=t)
        w_cut = backtester.weights_for(s, families.Indicators(m2))
        # decisions made at the close of day <= t must be identical
        np.testing.assert_allclose(w_full[: t + 1], w_cut[: t + 1], atol=1e-12,
                                   err_msg=f"look-ahead detected in {s['family']} at t={t}")


def test_execution_is_next_day(md_small):
    """A signal at the close of day t is traded at the open of day t+1, never on day t."""
    s = _spec(REPRESENTATIVE[0])
    ind = families.Indicators(md_small)
    target = backtester.weights_for(s, ind)
    layout = skeptic.make_layout(md_small)
    rc = backtester.ReturnsCache(md_small)
    r1 = backtester.run_one(s, ind, rc, layout, detail=True)
    t = int(np.argmax(target.sum(1) > 0))      # first day with any target position
    assert r1["cost"][t] == 0.0                  # nothing traded on the signal day itself
    assert r1["cost"][t + 1] > 0.0               # trade happens the next day


# ---------------------------------------------------------------------- 2
def test_costs_reduce_returns(md_small):
    layout = skeptic.make_layout(md_small)
    ind = families.Indicators(md_small)
    rc = backtester.ReturnsCache(md_small)
    for spec in REPRESENTATIVE:
        r = backtester.run_one(_spec(spec), ind, rc, layout, detail=True)
        gross, net = r["gross"].astype(float), r["net"].astype(float)
        if r["n_trades"] == 0:
            continue
        assert net.sum() < gross.sum(), f"costs did not reduce returns for {spec['family']}"
        assert np.all(net <= gross + 1e-9)
        assert r["oos_sharpe_cost"][1] >= r["oos_sharpe_cost"][2] >= r["oos_sharpe_cost"][3]


# ---------------------------------------------------------------------- 3 & 4
def _mini_run(kind, n=300, seed=5, tmp=None):
    import run
    md = loader.simulate(n_stocks=50, years=9, seed=seed, kind=kind, rf_annual=0.0)
    return run.pipeline(md, n, "simulated", out_dir=tmp, use_llm=False, build_dashboard=False, quiet=True)


def test_random_noise_has_almost_no_survivors(tmp_path):
    s = _mini_run("noise", tmp=str(tmp_path))
    k = s["kpis"]
    assert k["strategies_tested"] >= 250
    assert k["survival_rate_pct"] <= 1.0, f"noise produced {k['survivors']} survivors"


def test_injected_signal_is_found(tmp_path):
    s = _mini_run("trend", tmp=str(tmp_path))
    ranked = s["_ranked"]
    surv = ranked[ranked["survivor"]]
    assert len(surv) >= 1, "a real trend edge was injected but nothing survived"
    trendlike = {"trend", "breakout", "momentum", "macd", "volbreak", "squeeze", "combo"}
    assert surv.iloc[0]["family"] in trendlike
    # mean reversion is the wrong model for a trending world: it should not dominate
    assert (surv["family"] == "meanrev").mean() < 0.2


# ---------------------------------------------------------------------- 5
def test_spec_validation_rejects_junk():
    good = {"id": "X", "family": "trend", "params": {"fast": 20, "slow": 100, "type": "ema"},
            "universe": "nifty100", "rebalance": "daily", "stop_loss": 0.08}
    assert validate_spec(good)["params"]["fast"] == 20
    bad = [
        {**good, "family": "__import__('os').system('rm -rf /')"},
        {**good, "params": {"fast": 200, "slow": 100, "type": "ema"}},           # fast >= slow
        {**good, "params": {"fast": 20, "slow": 100, "type": "ema", "code": "exec('x')"}},
        {**good, "params": {"fast": "20", "slow": 100, "type": "ema"}},          # wrong type
        {**good, "stop_loss": 5},
        {**good, "rebalance": "hourly"},
        "not a dict",
    ]
    for b in bad:
        with pytest.raises(SpecError):
            validate_spec(b)
    text = 'Sure! ```json [{"family":"macd","params":{"fast":12,"slow":26,"signal":9,"zero_filter":false}}, {"family":"evil"}] ```'
    items = generator._parse_json_array(text)
    assert len(items) == 2


def test_generator_dedupes_and_counts():
    specs, rep = generator.generate(500, "nifty100", seed=1)
    keys = {json.dumps({k: s[k] for k in ("family", "params", "rebalance", "stop_loss")}, sort_keys=True) for s in specs}
    assert len(specs) == 500 == len(keys)
    assert set(rep["by_family"]) >= {"trend", "meanrev", "breakout", "momentum", "squeeze", "macd", "volbreak", "combo"}


# ---------------------------------------------------------------------- 6
def test_dashboard_kpis_match_summary(tmp_path):
    import run
    md = loader.simulate(n_stocks=40, years=8, seed=2, kind="regime")
    s = run.pipeline(md, 200, "simulated", out_dir=str(tmp_path), use_llm=False, build_dashboard=True, quiet=True)
    html = (tmp_path / "dashboard.html").read_text(encoding="utf-8")
    summ = json.loads((tmp_path / "summary.json").read_text())
    assert "SIMULATED" in html and "NOT FOR RESUME USE" in html
    assert "STRATEGYAUDIT // QUANT VALIDATION TERMINAL" in html
    payload = json.loads(re.search(r"const P = (\{.*?\});\nconst CFG", html, re.S).group(1).replace("<\\/", "</"))
    ids = {c["id"] for c in payload["charts"]}
    assert {"funnel", "cloud", "hist", "equity", "underwater", "monthly", "rolling", "mc", "param",
            "cost", "regime", "family", "corr"} <= ids
    assert 'id="lb"' in html          # chart 14: leaderboard table
    k = summ["kpis"]
    tiles = {t["label"]: t["value"] for t in payload["kpis"]}
    assert tiles["STRATEGIES TESTED"] == k["strategies_tested"]
    assert tiles["SURVIVORS"] == k["survivors"]
    assert tiles["SURVIVAL RATE"] == round(k["survival_rate_pct"], 2)
    assert tiles["BEST OOS SHARPE"] == round(k["best_oos_sharpe"], 2)
    assert tiles["BAR-EVALUATIONS"] == round(k["bar_evaluations_crore"], 1)
    assert tiles["ROWS OF DATA"] == round(k["rows_crore"], 3)
    rp = (tmp_path / "resume_pointer.txt").read_text()
    assert rp.startswith("NOT FOR RESUME USE")
    assert f"{k['strategies_tested']:,}" in rp


# ---------------------------------------------------------------------- 7
def test_cache_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    df = pd.DataFrame({"Open": [1.0, 2.0], "High": [1.0, 2.0], "Low": [1.0, 2.0], "Close": [1.0, 2.0],
                       "Volume": [10.0, 20.0], "Splits": [0.0, 0.0]},
                      index=pd.to_datetime(["2024-01-01", "2024-01-02"]))
    df.to_parquet(loader._cache_file("TEST"))
    start = date.today() - timedelta(days=100)
    loader._write_index({"TEST": {"downloaded": datetime.now().isoformat(), "start": start.isoformat()}})
    have, failed, sources = loader.fetch_prices(["TEST"], start, log=lambda *a: None)
    assert "TEST" in have and sources["cache"] == 1 and not failed
    assert not loader._cache_fresh({"downloaded": (datetime.now() - timedelta(days=30)).isoformat(),
                                    "start": start.isoformat()}, start)


def test_layout_needs_enough_history():
    md = loader.simulate(n_stocks=10, years=3, seed=1)
    with pytest.raises(skeptic.LayoutError):
        skeptic.make_layout(md)
