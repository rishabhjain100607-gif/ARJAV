"""
GENERATOR agent — proposes trading strategies as JSON specs.

Mode A (always on): deterministic sampler over the 7 base families, their
parameter grids, stop-losses, rebalancing choices, and AND/OR combinations of
two families (the combos are where thousands of variants come from).
Mode B (optional): asks Claude for NOVEL specs in the same JSON schema. Every
LLM spec is parsed with json.loads and validated; invalid ones are discarded.
"""
from __future__ import annotations

import json
import re

import numpy as np

import config
from strategies.spec import (BASE_FAMILIES, PARAM_SPACE, REBALANCE, STOP_LOSS_GRID,
                             SpecError, canonical_key, validate_params, validate_spec)


def _sample_params(fam: str, rng) -> dict:
    for _ in range(200):
        p = {}
        for name, rule in PARAM_SPACE[fam].items():
            choices = rule[1] if rule[0] == "choice" else rule[3]
            p[name] = choices[rng.integers(len(choices))]
            if isinstance(p[name], np.generic):
                p[name] = p[name].item()
        try:
            return validate_params(fam, p)
        except SpecError:
            continue
    raise RuntimeError(f"could not sample valid params for {fam}")


def _sample_spec(rng, universe: str, combo_share: float) -> dict:
    if rng.random() < combo_share:
        a, b = rng.choice(len(BASE_FAMILIES), size=2, replace=False)
        fa, fb = BASE_FAMILIES[a], BASE_FAMILIES[b]
        params = {"op": ["and", "or"][rng.integers(2)],
                  "a": {"family": fa, "params": _sample_params(fa, rng)},
                  "b": {"family": fb, "params": _sample_params(fb, rng)}}
        fam = "combo"
    else:
        fam = BASE_FAMILIES[rng.integers(len(BASE_FAMILIES))]
        params = _sample_params(fam, rng)
    sl = STOP_LOSS_GRID[rng.integers(len(STOP_LOSS_GRID))]
    reb = REBALANCE[0] if rng.random() < 0.7 else REBALANCE[1]
    return {"family": fam, "params": params, "universe": universe, "rebalance": reb,
            "stop_loss": sl, "source": "sampler"}


LLM_SYSTEM = (
    "You are the Generator agent in a quantitative research system. You propose "
    "long-only daily trading strategies for Indian large-cap equities as JSON specs. "
    "You never write code. Output only a JSON array."
)


def _llm_prompt(n: int, universe: str, seen_examples: list) -> str:
    space = {f: {k: (v[1] if v[0] == "choice" else {"min": v[1], "max": v[2]}) for k, v in s.items()}
             for f, s in PARAM_SPACE.items()}
    return (
        f"Propose {n} NOVEL, economically motivated strategy specs. Allowed families and "
        f"parameter ranges (inclusive):\n{json.dumps(space)}\n\n"
        "A spec is: {\"family\": <family>, \"params\": {...all params of that family...}, "
        "\"rebalance\": \"daily\"|\"weekly\", \"stop_loss\": null or 0.01-0.5}.\n"
        "You may also use family \"combo\": {\"family\":\"combo\",\"params\":{\"op\":\"and\"|\"or\","
        "\"a\":{\"family\":..,\"params\":{..}},\"b\":{\"family\":..,\"params\":{..}}}}.\n"
        "Constraints: trend fast<slow; macd fast<slow; breakout exit_n<entry_n; volbreak exit_n<n; "
        "meanrev entry<exit. Avoid these already-tested examples:\n"
        f"{json.dumps(seen_examples[:6])}\n"
        f"Universe is {universe}. Reply with ONLY the JSON array, no prose."
    )


def _parse_json_array(text: str):
    if not text:
        return []
    m = re.search(r"\[.*\]", text, flags=re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def generate(n: int, universe: str, seed: int = config.SEED, llm=None, log=print,
             combo_share: float = 0.45) -> tuple[list, dict]:
    """Return (specs, report). Specs are validated, de-duplicated and given ids."""
    n = int(min(max(n, 1), config.MAX_STRATEGIES))
    rng = np.random.default_rng(seed)
    specs, seen = [], set()
    report = {"requested": n, "llm_proposed": 0, "llm_valid": 0, "llm_invalid": 0,
              "duplicates_removed": 0, "llm_status": getattr(llm, "status", "off")}

    # ---- Mode B: LLM novel specs (bounded share, validated)
    if llm is not None and llm.available:
        target = min(config.LLM_GENERATOR_CALLS * config.LLM_SPECS_PER_CALL, n // 4)
        examples = [_sample_spec(rng, universe, combo_share) for _ in range(6)]
        for _ in range(config.LLM_GENERATOR_CALLS):
            if len(specs) >= target or not llm.available:
                break
            text = llm.ask(LLM_SYSTEM, _llm_prompt(config.LLM_SPECS_PER_CALL, universe, examples))
            items = _parse_json_array(text)
            report["llm_proposed"] += len(items)
            for it in items:
                try:
                    if isinstance(it, dict):
                        it = {**it, "universe": universe, "source": "llm"}
                    s = validate_spec(it)
                except SpecError:
                    report["llm_invalid"] += 1
                    continue
                k = canonical_key(s)
                if k in seen:
                    report["duplicates_removed"] += 1
                    continue
                seen.add(k)
                s["source"] = "llm"
                specs.append(s)
                report["llm_valid"] += 1
        if report["llm_proposed"]:
            log(f"   Claude proposed {report['llm_proposed']} specs: {report['llm_valid']} valid, "
                f"{report['llm_invalid']} rejected by the schema")

    # ---- Mode A: deterministic sampler
    tries = 0
    while len(specs) < n and tries < n * 50:
        tries += 1
        s = validate_spec(_sample_spec(rng, universe, combo_share))
        s["source"] = "sampler"
        k = canonical_key(s)
        if k in seen:
            report["duplicates_removed"] += 1
            continue
        seen.add(k)
        specs.append(s)
    for i, s in enumerate(specs):
        s["id"] = f"S{i:06d}"
    report["generated"] = len(specs)
    report["by_family"] = {f: sum(1 for s in specs if s["family"] == f)
                           for f in BASE_FAMILIES + ["combo"]}
    return specs, report


def neighbours(spec: dict, k: int = config.STABILITY_MAX_NEIGHBOURS, seed: int = 0) -> list:
    """Parameter-perturbed copies (+/-15% on each numeric parameter), still valid."""
    lo, hi = config.STABILITY_PERTURB
    out, seen = [], {canonical_key(spec)}

    def numeric_names(fam):
        return [n for n, r in PARAM_SPACE[fam].items() if r[0] in ("int", "float")]

    def bump(fam, params, name, mult):
        p = dict(params)
        rule = PARAM_SPACE[fam][name]
        v = p[name] * mult
        v = min(max(v, rule[1]), rule[2])
        if rule[0] == "int":
            v = int(round(v))
            if v == params[name]:
                v = params[name] + (1 if mult > 1 else -1)
                v = min(max(v, rule[1]), rule[2])
        p[name] = v
        return p

    cands = []
    if spec["family"] == "combo":
        for leg in ("a", "b"):
            sub = spec["params"][leg]
            for name in numeric_names(sub["family"]):
                for m in (lo, hi):
                    newp = json.loads(json.dumps(spec["params"]))
                    newp[leg]["params"] = bump(sub["family"], sub["params"], name, m)
                    cands.append({**spec, "params": newp})
    else:
        for name in numeric_names(spec["family"]):
            for m in (lo, hi):
                cands.append({**spec, "params": bump(spec["family"], spec["params"], name, m)})
    if spec.get("stop_loss"):
        for m in (lo, hi):
            cands.append({**spec, "stop_loss": round(spec["stop_loss"] * m, 4)})
    rng = np.random.default_rng(seed)
    rng.shuffle(cands)
    for c in cands:
        try:
            v = validate_spec(c)
        except SpecError:
            continue
        key = canonical_key(v)
        if key in seen:
            continue
        seen.add(key)
        v["id"] = spec["id"] + f"-n{len(out)}"
        out.append(v)
        if len(out) >= k:
            break
    return out


def grid_variants(spec: dict, mults=(0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.4)):
    """Two-parameter grid around a spec for the parameter-stability heatmap.
    Returns (param_x, param_y, xs, ys, {(i,j): spec or None})."""
    if spec["family"] == "combo":
        fam, base, path = spec["params"]["a"]["family"], spec["params"]["a"]["params"], "a"
    else:
        fam, base, path = spec["family"], spec["params"], None
    nums = [n for n, r in PARAM_SPACE[fam].items() if r[0] in ("int", "float")]
    if len(nums) < 2:
        return None
    px, py = nums[0], nums[1]
    xs, ys, cells = [], [], {}
    for i, mx in enumerate(mults):
        for j, my in enumerate(mults):
            p = dict(base)
            for name, m, store in ((px, mx, xs), (py, my, ys)):
                rule = PARAM_SPACE[fam][name]
                v = min(max(base[name] * m, rule[1]), rule[2])
                p[name] = int(round(v)) if rule[0] == "int" else round(v, 3)
            if j == 0:
                xs.append(p[px])
            if i == 0:
                ys.append(p[py])
            if path:
                newp = json.loads(json.dumps(spec["params"]))
                newp["a"]["params"] = p
                cand = {**spec, "params": newp}
            else:
                cand = {**spec, "params": p}
            try:
                v = validate_spec(cand)
                v["id"] = f"{spec['id']}-g{i}{j}"
                cells[(i, j)] = v
            except SpecError:
                cells[(i, j)] = None
    return {"family": fam, "px": px, "py": py, "xs": xs, "ys": ys, "cells": cells}
