"""
Strategy SPEC schema + validation.

A strategy is pure DATA (JSON), never code. The Generator (deterministic or LLM)
can only produce specs; this module rejects anything that does not match the
schema, so no model output is ever executed.

Example:
{"id":"S000123","family":"trend","params":{"fast":20,"slow":100,"type":"ema"},
 "universe":"nifty100","rebalance":"daily","stop_loss":0.08}
"""
from __future__ import annotations

import json

# kind, low, high, grid (grid = values the deterministic generator samples from;
# LLM specs may use any value inside [low, high])
PARAM_SPACE = {
    "trend": {
        "fast": ("int", 3, 80, [5, 8, 10, 13, 15, 20, 25, 30, 40, 50, 60]),
        "slow": ("int", 20, 300, [50, 75, 100, 125, 150, 175, 200, 250]),
        "type": ("choice", ["sma", "ema"]),
    },
    "meanrev": {
        "rsi_n": ("int", 2, 30, [2, 3, 5, 7, 10, 14, 21]),
        "entry": ("float", 5, 45, [10, 15, 20, 25, 30, 35]),
        "exit": ("float", 40, 85, [50, 55, 60, 65, 70]),
        "filter": ("choice", ["none", "sma200"]),
    },
    "breakout": {
        "entry_n": ("int", 10, 300, [20, 40, 55, 60, 100, 120, 150, 200, 250]),
        "exit_n": ("int", 5, 150, [10, 15, 20, 30, 40, 50, 60]),
    },
    "momentum": {
        "lookback": ("int", 10, 300, [21, 42, 63, 126, 189, 252]),
        "skip": ("int", 0, 30, [0, 5, 21]),
        "rebalance_days": ("int", 1, 126, [5, 10, 21, 42, 63]),
    },
    "squeeze": {
        "bb_n": ("int", 5, 60, [10, 15, 20, 30, 40]),
        "k": ("float", 1.0, 3.5, [1.5, 2.0, 2.5]),
        "squeeze_lookback": ("int", 20, 300, [60, 120, 250]),
        "squeeze_pct": ("float", 0.05, 0.5, [0.1, 0.2, 0.3]),
    },
    "macd": {
        "fast": ("int", 3, 30, [8, 12, 16]),
        "slow": ("int", 10, 80, [21, 26, 34, 40]),
        "signal": ("int", 3, 20, [5, 9, 12]),
        "zero_filter": ("choice", [False, True]),
    },
    "volbreak": {
        "n": ("int", 10, 250, [20, 40, 55, 100]),
        "exit_n": ("int", 5, 120, [10, 20, 30]),
        "vol_n": ("int", 5, 120, [20, 50]),
        "vol_mult": ("float", 1.0, 5.0, [1.5, 2.0, 2.5, 3.0]),
    },
}
BASE_FAMILIES = list(PARAM_SPACE)
FAMILIES = BASE_FAMILIES + ["combo"]
FAMILY_LABELS = {
    "trend": "Trend (MA crossover)", "meanrev": "Mean reversion (RSI)",
    "breakout": "Breakout (Donchian)", "momentum": "Cross-sectional momentum",
    "squeeze": "Volatility squeeze", "macd": "MACD", "volbreak": "Volume breakout",
    "combo": "Combo (AND/OR)",
}
REBALANCE = ["daily", "weekly"]
STOP_LOSS_GRID = [None, 0.05, 0.08, 0.12, 0.15]
UNIVERSES = ["nifty50", "nifty100", "nifty200", "simulated"]


class SpecError(ValueError):
    pass


def _check_constraints(family: str, p: dict) -> None:
    if family == "trend" and not p["fast"] < p["slow"]:
        raise SpecError("trend: fast must be < slow")
    if family == "breakout" and not p["exit_n"] < p["entry_n"]:
        raise SpecError("breakout: exit_n must be < entry_n")
    if family == "macd" and not p["fast"] < p["slow"]:
        raise SpecError("macd: fast must be < slow")
    if family == "volbreak" and not p["exit_n"] < p["n"]:
        raise SpecError("volbreak: exit_n must be < n")
    if family == "meanrev" and not p["entry"] < p["exit"]:
        raise SpecError("meanrev: entry must be < exit")


def validate_params(family: str, params: dict) -> dict:
    """Return a cleaned copy of params, or raise SpecError."""
    if family not in PARAM_SPACE:
        raise SpecError(f"unknown family '{family}'")
    if not isinstance(params, dict):
        raise SpecError("params must be an object")
    space = PARAM_SPACE[family]
    extra = set(params) - set(space)
    if extra:
        raise SpecError(f"unknown params for {family}: {sorted(extra)}")
    out = {}
    for name, rule in space.items():
        if name not in params:
            raise SpecError(f"{family}: missing param '{name}'")
        v = params[name]
        kind = rule[0]
        if kind == "choice":
            if v not in rule[1]:
                raise SpecError(f"{family}.{name} must be one of {rule[1]}")
            out[name] = v
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise SpecError(f"{family}.{name} must be a number")
        lo, hi = rule[1], rule[2]
        if not (lo <= v <= hi):
            raise SpecError(f"{family}.{name}={v} outside [{lo}, {hi}]")
        out[name] = int(round(v)) if kind == "int" else round(float(v), 4)
    _check_constraints(family, out)
    return out


def validate_spec(spec: dict) -> dict:
    """Validate a full spec (any source). Returns a cleaned spec or raises SpecError."""
    if not isinstance(spec, dict):
        raise SpecError("spec must be a JSON object")
    fam = spec.get("family")
    clean = {"id": str(spec.get("id", "")), "family": fam}
    if fam == "combo":
        p = spec.get("params", {})
        if not isinstance(p, dict) or p.get("op") not in ("and", "or"):
            raise SpecError("combo needs params.op 'and' or 'or'")
        legs = []
        for leg in ("a", "b"):
            sub = p.get(leg)
            if not isinstance(sub, dict) or sub.get("family") not in BASE_FAMILIES:
                raise SpecError(f"combo leg '{leg}' must be a base family")
            legs.append({"family": sub["family"], "params": validate_params(sub["family"], sub.get("params", {}))})
        if legs[0] == legs[1]:
            raise SpecError("combo legs must differ")
        clean["params"] = {"op": p["op"], "a": legs[0], "b": legs[1]}
    else:
        clean["params"] = validate_params(fam, spec.get("params", {}))
    uni = spec.get("universe", "nifty100")
    if uni not in UNIVERSES:
        raise SpecError(f"universe must be one of {UNIVERSES}")
    clean["universe"] = uni
    reb = spec.get("rebalance", "daily")
    if reb not in REBALANCE:
        raise SpecError(f"rebalance must be one of {REBALANCE}")
    clean["rebalance"] = reb
    sl = spec.get("stop_loss", None)
    if sl is not None:
        if isinstance(sl, bool) or not isinstance(sl, (int, float)) or not (0.01 <= sl <= 0.5):
            raise SpecError("stop_loss must be null or a number between 0.01 and 0.5")
        sl = round(float(sl), 4)
    clean["stop_loss"] = sl
    if spec.get("source"):
        clean["source"] = str(spec["source"])[:12]
    return clean


def canonical_key(spec: dict) -> str:
    """Identity of a spec ignoring id/source, for de-duplication."""
    body = {k: spec[k] for k in ("family", "params", "rebalance", "stop_loss")}
    return json.dumps(body, sort_keys=True, default=str)


def describe(spec: dict) -> str:
    """Short human-readable description."""
    def base(fam, p):
        if fam == "trend":
            return f"{p['type'].upper()} {p['fast']}/{p['slow']} crossover"
        if fam == "meanrev":
            f = " >SMA200" if p["filter"] == "sma200" else ""
            return f"RSI({p['rsi_n']}) <{p['entry']:g} buy, >{p['exit']:g} sell{f}"
        if fam == "breakout":
            return f"Donchian {p['entry_n']}d high / {p['exit_n']}d low"
        if fam == "momentum":
            return f"Top-decile {p['lookback']}d momentum (skip {p['skip']}), rebal {p['rebalance_days']}d"
        if fam == "squeeze":
            return f"BB({p['bb_n']},{p['k']:g}) squeeze<{p['squeeze_pct']:g} of {p['squeeze_lookback']}d"
        if fam == "macd":
            z = " +zero" if p["zero_filter"] else ""
            return f"MACD {p['fast']}/{p['slow']}/{p['signal']}{z}"
        if fam == "volbreak":
            return f"{p['n']}d breakout, vol>{p['vol_mult']:g}x{p['vol_n']}d, exit {p['exit_n']}d low"
        return fam
    if spec["family"] == "combo":
        p = spec["params"]
        d = f"[{base(p['a']['family'], p['a']['params'])}] {p['op'].upper()} [{base(p['b']['family'], p['b']['params'])}]"
    else:
        d = base(spec["family"], spec["params"])
    extras = []
    if spec.get("stop_loss"):
        extras.append(f"SL {spec['stop_loss']:.0%}")
    if spec.get("rebalance") == "weekly":
        extras.append("weekly")
    return d + (f" ({', '.join(extras)})" if extras else "")
