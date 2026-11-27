"""
Builds results/dashboard.html: one self-contained file (Plotly JS inlined, works
offline). Every number shown is read from this run's computed results.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from jinja2 import Environment, FileSystemLoader, select_autoescape
from plotly.offline import get_plotlyjs

import config
from agents import backtester
from analytics import metrics
from strategies.spec import FAMILY_LABELS

# validated categorical palette (dark surface), neutral benchmark, reserved loss red
C = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]
BENCH = "#8b95a5"
LOSS = "#eb6263"
GOOD = "#0aac23"
SURFACE = "#0d1117"
GRID = "rgba(150,170,190,0.10)"
TEXT = "#c9d1d9"
MUTED = "#7d8794"
FONT = "JetBrains Mono, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace"


def _base_layout(title=None, height=380, **kw):
    lay = dict(
        height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=TEXT, size=11),
        margin=dict(l=56, r=18, t=36 if title else 14, b=46),
        hoverlabel=dict(bgcolor="#161b22", bordercolor="#30363d", font=dict(family=FONT, color=TEXT, size=11)),
        legend=dict(orientation="h", y=-0.18, x=0, font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor="#30363d", tickfont=dict(color=MUTED)),
        yaxis=dict(gridcolor=GRID, zerolinecolor="rgba(150,170,190,0.25)", linecolor="#30363d",
                   tickfont=dict(color=MUTED)),
    )
    if title:
        lay["title"] = dict(text=title, font=dict(size=12, color=MUTED), x=0.01, y=0.98)
    lay.update(kw)
    return lay


def _ds(n):
    return max(1, int(np.ceil(n / config.MAX_PLOT_POINTS)))


def _dates(md, a, b, step):
    return [d.strftime("%Y-%m-%d") for d in md.dates[a:b:step]]


def _fig_json(fig):
    return json.loads(fig.to_json())


# ====================================================================== charts
def chart_funnel(ev):
    names = [n for n, _ in ev["funnel"]]
    vals = [v for _, v in ev["funnel"]]
    colors = ["#1f6fc5", "#2a7fd8", "#338ced", "#4c9cf0", "#6eb0f3", GOOD]
    fig = go.Figure(go.Funnel(
        y=names, x=vals, textinfo="value+percent initial",
        marker=dict(color=colors, line=dict(color=SURFACE, width=2)),
        connector=dict(fillcolor="rgba(51,140,237,0.10)", line=dict(color="#30363d")),
        hovertemplate="%{y}<br>%{x:,} strategies (%{percentInitial:.2%} of tested)<extra></extra>",
        textfont=dict(family=FONT, color="#ffffff"),
    ))
    fig.update_layout(**_base_layout(height=360, margin=dict(l=220, r=20, t=14, b=20)))
    return fig


def chart_cloud(table):
    t = table[~table["error"]]
    rej, srv = t[~t["survivor"]], t[t["survivor"]]
    lo = float(np.nanmin([t["is_sharpe"].min(), t["oos_sharpe"].min(), -1]))
    hi = float(np.nanmax([t["is_sharpe"].max(), t["oos_sharpe"].max(), 1]))
    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=rej["is_sharpe"], y=rej["oos_sharpe"], mode="markers", name=f"Rejected ({len(rej):,})",
        marker=dict(size=5, color=BENCH, opacity=0.35, line=dict(width=0)),
        text=rej["id"] + " " + rej["description"],
        hovertemplate="%{text}<br>IS Sharpe %{x:.2f} | OOS Sharpe %{y:.2f}<extra>REJECTED</extra>"))
    fig.add_trace(go.Scattergl(
        x=srv["is_sharpe"], y=srv["oos_sharpe"], mode="markers", name=f"Survivors ({len(srv):,})",
        marker=dict(size=9, color=C[2], line=dict(color=SURFACE, width=2)),
        text=srv["id"] + " " + srv["description"],
        hovertemplate="%{text}<br>IS Sharpe %{x:.2f} | OOS Sharpe %{y:.2f}<extra>SURVIVOR</extra>"))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="y = x (no decay)",
                             line=dict(color=C[3], dash="dash", width=2), hoverinfo="skip"))
    fig.update_layout(**_base_layout(height=420))
    fig.update_xaxes(title="In-sample Sharpe (first 3 years)")
    fig.update_yaxes(title="Walk-forward out-of-sample Sharpe")
    return fig


def chart_hist(table):
    t = table[~table["error"]]
    fig = go.Figure()
    for col, name, c in (("is_sharpe", "In-sample", C[0]), ("oos_sharpe", "Out-of-sample", C[1])):
        fig.add_trace(go.Histogram(x=t[col], name=name, opacity=0.62, marker=dict(color=c, line=dict(color=SURFACE, width=1)),
                                   nbinsx=70, hovertemplate=name + " Sharpe %{x}<br>%{y} strategies<extra></extra>"))
    fig.update_layout(**_base_layout(height=380, barmode="overlay"))
    fig.update_xaxes(title="Sharpe ratio (annualised, above risk-free)")
    fig.update_yaxes(title="Number of strategies")
    return fig


def _top_indices(ranked, k):
    return list(ranked.index[:k])


def chart_equity(md, L, ranked, R, bench_r, ew_r):
    o0 = L["oos_start"]
    D = md.n_days
    step = _ds(D - o0)
    x = _dates(md, o0, D, step)
    fig = go.Figure()
    top = _top_indices(ranked, config.TOP_N_CHARTS)
    best_eq = None
    for n, i in enumerate(top):
        eq = metrics.equity(R[i, o0:].astype(float))
        if n == 0:
            best_eq = eq
        lab = ranked.at[i, "id"] + ("" if ranked.at[i, "survivor"] else " (REJECTED)")
        fig.add_trace(go.Scatter(x=x, y=eq[::step], mode="lines", name=lab, line=dict(color=C[n % 5], width=2),
                                 hovertemplate=lab + " %{x}: %{y:.2f}x<extra></extra>"))
    for r, name, dash in ((bench_r, md.bench_name, "solid"), (ew_r, "Equal-weight universe", "dot")):
        eq = metrics.equity(r[o0:])
        fig.add_trace(go.Scatter(x=x, y=eq[::step], mode="lines", name=name, line=dict(color=BENCH, width=2, dash=dash),
                                 hovertemplate=name + " %{x}: %{y:.2f}x<extra></extra>"))
    shapes = []
    if best_eq is not None:
        dd = best_eq / np.maximum.accumulate(best_eq) - 1
        inside = dd < -0.10
        start = None
        dates = md.dates[o0:]
        for k, flag in enumerate(np.append(inside, False)):
            if flag and start is None:
                start = k
            if not flag and start is not None:
                shapes.append(dict(type="rect", xref="x", yref="paper", x0=str(dates[start].date()),
                                   x1=str(dates[min(k, len(dates) - 1)].date()), y0=0, y1=1,
                                   fillcolor="rgba(235,98,99,0.10)", line=dict(width=0), layer="below"))
                start = None
    h0 = L["holdout_start"]
    shapes.append(dict(type="rect", xref="x", yref="paper", x0=str(md.dates[h0].date()), x1=str(md.dates[-1].date()),
                       y0=0, y1=1, fillcolor="rgba(210,142,5,0.08)", line=dict(color="rgba(210,142,5,0.5)", width=1, dash="dot"),
                       layer="below"))
    fig.update_layout(**_base_layout(height=420, shapes=shapes, annotations=[dict(
        x=str(md.dates[h0].date()), y=1, xref="x", yref="paper", text="SEALED HOLDOUT", showarrow=False,
        xanchor="left", yanchor="bottom", font=dict(color=C[3], size=10))]))
    fig.update_yaxes(type="log", title="Growth of Rs 1 (log scale)")
    return fig


def chart_underwater(md, L, R, bench_r, i, label):
    e0 = L["eval_start"]
    step = _ds(md.n_days - e0)
    x = _dates(md, e0, md.n_days, step)
    dd = metrics.drawdown(R[i, e0:].astype(float))
    db = metrics.drawdown(bench_r[e0:])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=dd[::step] * 100, mode="lines", name=label, fill="tozeroy",
                             line=dict(color=LOSS, width=2), fillcolor="rgba(235,98,99,0.22)",
                             hovertemplate=label + " %{x}: %{y:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=db[::step] * 100, mode="lines", name=md.bench_name,
                             line=dict(color=BENCH, width=2), hovertemplate=md.bench_name + " %{x}: %{y:.1f}%<extra></extra>"))
    fig.update_layout(**_base_layout(height=360))
    fig.update_yaxes(title="Drawdown from peak (%)", ticksuffix="%")
    return fig


def chart_monthly(md, L, R, i):
    e0 = L["eval_start"]
    m = metrics.monthly_returns(R[i, e0:].astype(float), md.dates[e0:])
    df = pd.DataFrame({"y": m.index.year, "m": m.index.month, "r": m.values * 100})
    piv = df.pivot(index="y", columns="m", values="r").reindex(columns=range(1, 13))
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    z = piv.values
    lim = float(np.nanpercentile(np.abs(z), 95)) if np.isfinite(z).any() else 5.0
    txt = [[("" if not np.isfinite(v) else f"{v:.1f}") for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=months, y=[str(y) for y in piv.index], zmin=-lim, zmax=lim, xgap=2, ygap=2,
        colorscale=[[0, LOSS], [0.5, "#262c36"], [1, C[2]]], text=txt, texttemplate="%{text}",
        textfont=dict(size=9, color="#e6edf3"), colorbar=dict(title="%", thickness=10, tickfont=dict(color=MUTED)),
        hovertemplate="%{y} %{x}: %{z:.2f}%<extra></extra>"))
    fig.update_layout(**_base_layout(height=max(300, 26 * len(piv) + 80)))
    fig.update_yaxes(autorange="reversed", type="category")
    return fig


def chart_rolling(md, L, R, bench_r, i, label):
    e0 = L["eval_start"]
    rs = metrics.rolling_sharpe(R[i, e0:].astype(float), md.rf_daily)
    rb = metrics.rolling_sharpe(bench_r[e0:], md.rf_daily)
    step = _ds(md.n_days - e0)
    x = _dates(md, e0, md.n_days, step)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=rs[::step], mode="lines", name=label, line=dict(color=C[0], width=2),
                             hovertemplate=label + " %{x}: %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=rb[::step], mode="lines", name=md.bench_name, line=dict(color=BENCH, width=2),
                             hovertemplate=md.bench_name + " %{x}: %{y:.2f}<extra></extra>"))
    h0 = L["holdout_start"]
    fig.update_layout(**_base_layout(height=360, shapes=[
        dict(type="rect", xref="x", yref="paper", x0=str(md.dates[h0].date()), x1=str(md.dates[-1].date()), y0=0, y1=1,
             fillcolor="rgba(210,142,5,0.08)", line=dict(width=0), layer="below"),
        dict(type="line", xref="paper", x0=0, x1=1, y0=0, y1=0, line=dict(color="rgba(150,170,190,0.4)", width=1))]))
    fig.update_yaxes(title="Rolling 252-day Sharpe")
    return fig


def chart_mc(mc, label):
    fan = mc["fan"]
    x = list(range(1, len(fan["p50"]) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=fan["p95"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=fan["p5"], mode="lines", fill="tonexty", fillcolor="rgba(51,140,237,0.16)",
                             line=dict(width=0), name="5th-95th percentile", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=fan["p75"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=fan["p25"], mode="lines", fill="tonexty", fillcolor="rgba(51,140,237,0.34)",
                             line=dict(width=0), name="25th-75th percentile", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=fan["p50"], mode="lines", name="Median path", line=dict(color=C[0], width=2),
                             customdata=np.column_stack([fan["p5"], fan["p25"], fan["p75"], fan["p95"]]),
                             hovertemplate="Day %{x}<br>median %{y:.3f}x<br>p5 %{customdata[0]:.3f} | p25 %{customdata[1]:.3f}"
                                           "<br>p75 %{customdata[2]:.3f} | p95 %{customdata[3]:.3f}<extra></extra>"))
    fig.update_layout(**_base_layout(height=380, shapes=[dict(type="line", xref="paper", x0=0, x1=1, y0=1, y1=1,
                                                              line=dict(color=LOSS, width=1, dash="dot"))],
                                     annotations=[dict(xref="paper", yref="paper", x=0.02, y=0.97, showarrow=False,
                                                       align="left", xanchor="left",
                                                       text=(f"P(loss over 1y) = {mc['prob_loss']:.1%}<br>"
                                                             f"5th-pct return = {mc['p5_return']:.1%}<br>"
                                                             f"95th-pct max DD = {mc['p95_max_dd']:.1%}"),
                                                       font=dict(color=TEXT, size=11), bgcolor="rgba(13,17,23,0.85)",
                                                       bordercolor="#30363d")]))
    fig.update_xaxes(title=f"Trading days ahead ({mc['n_paths']:,} bootstrap paths, {mc['block']}-day blocks)")
    fig.update_yaxes(title="Growth of Rs 1")
    return fig


def chart_param_heat(heat):
    z = np.array(heat["z"], dtype=float)
    lim = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0
    txt = [[("" if not np.isfinite(v) else f"{v:.2f}") for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=[str(v) for v in heat["xs"]], y=[str(v) for v in heat["ys"]], zmin=-lim, zmax=lim, xgap=2, ygap=2,
        colorscale=[[0, LOSS], [0.5, "#262c36"], [1, C[0]]], text=txt, texttemplate="%{text}",
        textfont=dict(size=10, color="#e6edf3"), colorbar=dict(title="OOS<br>Sharpe", thickness=10),
        hovertemplate=heat["px"] + "=%{x}, " + heat["py"] + "=%{y}<br>OOS Sharpe %{z:.2f}<extra></extra>"))
    mid = len(heat["xs"]) // 2
    fig.update_layout(**_base_layout(height=380, shapes=[dict(type="rect", xref="x", yref="y",
                                     x0=mid - 0.5, x1=mid + 0.5, y0=mid - 0.5, y1=mid + 0.5,
                                     line=dict(color=C[3], width=2))]))
    fig.update_xaxes(title=f"{FAMILY_LABELS.get(heat['family'], heat['family'])}: {heat['px']}", type="category")
    fig.update_yaxes(title=heat["py"], type="category")
    return fig


def chart_cost(ranked):
    top = ranked.head(config.TOP_N_CHARTS)
    fig = go.Figure()
    shades = ["#6eb0f3", "#338ced", "#1757ac"]
    for m, c in zip(config.COST_STRESS_MULTS, shades):
        fig.add_trace(go.Bar(x=top["id"], y=top[f"sharpe_{m}x"], name=f"{m}x costs", marker=dict(color=c, line=dict(color=SURFACE, width=2)),
                             hovertemplate="%{x} at " + f"{m}x" + " costs: Sharpe %{y:.2f}<extra></extra>"))
    fig.update_layout(**_base_layout(height=360, barmode="group", bargap=0.25))
    fig.update_yaxes(title="Out-of-sample Sharpe")
    return fig


def chart_regime(ranked, bench_reg):
    top = ranked.head(config.TOP_N_CHARTS)
    names = list(top["id"]) + ["Benchmark"]
    fig = go.Figure()
    for n, g in enumerate(("bull", "bear", "sideways")):
        vals = list(top[f"regime_{g}"]) + [bench_reg.get(g)]
        fig.add_trace(go.Bar(x=names, y=vals, name=g.title(), marker=dict(color=C[[0, 1, 3][n]], line=dict(color=SURFACE, width=2)),
                             hovertemplate="%{x} in " + g + " markets: Sharpe %{y:.2f}<extra></extra>"))
    fig.update_layout(**_base_layout(height=360, barmode="group", bargap=0.25))
    fig.update_yaxes(title="Out-of-sample Sharpe by regime")
    return fig


def chart_family(table, wfo, fam_pbo):
    rows = []
    for f, g in table[~table["error"]].groupby("family"):
        rows.append((f, len(g), int(g["survivor"].sum()), 100.0 * g["survivor"].mean(),
                     (wfo.get(f) or {}).get("wfo_oos_sharpe"), fam_pbo.get(f)))
    rows.sort(key=lambda r: r[3])
    fig = go.Figure(go.Bar(
        y=[FAMILY_LABELS.get(r[0], r[0]) for r in rows], x=[r[3] for r in rows], orientation="h",
        marker=dict(color=C[2], line=dict(color=SURFACE, width=2)),
        text=[f"{r[3]:.1f}%" for r in rows], textposition="outside", textfont=dict(color=TEXT),
        customdata=[[r[1], r[2], r[4] if r[4] is not None else float("nan"), r[5] if r[5] is not None else float("nan")] for r in rows],
        hovertemplate="%{y}<br>survival %{x:.2f}% (%{customdata[1]} of %{customdata[0]})"
                      "<br>walk-forward-optimised OOS Sharpe %{customdata[2]:.2f}<br>PBO %{customdata[3]:.0%}<extra></extra>"))
    fig.update_layout(**_base_layout(height=360, margin=dict(l=190, r=40, t=14, b=40)))
    top = max([r[3] for r in rows] + [0.0])
    fig.update_xaxes(title="Survival rate (%)", ticksuffix="%", range=[0, max(1.0, top * 1.25)])
    return fig


def chart_corr(md, L, ranked, R):
    top = _top_indices(ranked, 10)
    o0, h0 = L["oos_start"], L["holdout_start"]
    if len(top) < 2:
        return None
    M = np.corrcoef(R[top, o0:h0].astype(float))
    ids = [ranked.at[i, "id"] for i in top]
    fig = go.Figure(go.Heatmap(z=M, x=ids, y=ids, zmin=-1, zmax=1, xgap=2, ygap=2,
                               colorscale=[[0, C[1]], [0.5, "#262c36"], [1, C[0]]],
                               text=[[f"{v:.2f}" for v in row] for row in M], texttemplate="%{text}",
                               textfont=dict(size=9, color="#e6edf3"), colorbar=dict(thickness=10),
                               hovertemplate="%{x} vs %{y}: %{z:.2f}<extra></extra>"))
    fig.update_layout(**_base_layout(height=420, margin=dict(l=80, r=18, t=14, b=80)))
    fig.update_yaxes(autorange="reversed")
    return fig


def chart_pbo(pbo):
    lg = np.array(pbo["logits"])
    fig = go.Figure(go.Histogram(x=lg, nbinsx=60, marker=dict(color=C[4], line=dict(color=SURFACE, width=1)),
                                 hovertemplate="logit %{x}<br>%{y} splits<extra></extra>", name="CSCV splits"))
    fig.update_layout(**_base_layout(height=360, shapes=[dict(type="line", x0=0, x1=0, yref="paper", y0=0, y1=1,
                                                              line=dict(color=C[3], width=2, dash="dash"))],
                                     annotations=[dict(xref="paper", yref="paper", x=0.02, y=0.96, showarrow=False, xanchor="left",
                                                       text=f"PBO = {pbo['pbo']:.1%} of {pbo['n_splits']:,} splits left of 0",
                                                       font=dict(color=TEXT), bgcolor="rgba(13,17,23,0.85)")]))
    fig.update_xaxes(title="Logit of the in-sample winner's out-of-sample rank (left of 0 = below median)")
    fig.update_yaxes(title="Number of splits")
    return fig


def chart_decay(wfo):
    fams = [f for f in list(FAMILY_LABELS) + ["ALL"] if f in wfo]
    labels = [FAMILY_LABELS.get(f, "All strategies") for f in fams]
    fig = go.Figure()
    series = (("is_best_is_sharpe", "Best backtest: in-sample Sharpe", C[0]),
              ("is_best_oos_sharpe", "Same strategy: out-of-sample", C[1]),
              ("wfo_oos_sharpe", "Walk-forward re-optimised each year", C[2]))
    for key, name, c in series:
        fig.add_trace(go.Bar(x=labels, y=[wfo[f][key] for f in fams], name=name,
                             marker=dict(color=c, line=dict(color=SURFACE, width=2)),
                             hovertemplate="%{x}<br>" + name + ": %{y:.2f}<extra></extra>"))
    fig.update_layout(**_base_layout(height=380, barmode="group", bargap=0.2))
    fig.update_yaxes(title="Sharpe ratio")
    return fig


# ====================================================================== build
def _fmt(v, kind="f2"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    if kind == "pct":
        return f"{v * 100:.1f}%"
    if kind == "int":
        return f"{int(v):,}"
    return f"{v:.2f}"


def build_dashboard(md, L, specs, ev, verdict, summary, heat, out_dir):
    ranked = verdict["ranked"]
    R = ev["R"]
    bench_r = backtester.benchmark_returns(md)
    ew_r = backtester.equal_weight_returns(md)
    best = verdict["best_idx"]
    best_label = ranked.at[best, "id"] + ("" if ranked.at[best, "survivor"] else " (best candidate, REJECTED)")
    from agents.skeptic import regimes
    lab = regimes(md)[L["oos_start"]:L["holdout_start"]]
    bx = bench_r[L["oos_start"]:L["holdout_start"]]
    bench_reg = {g: (metrics.sharpe(bx[lab == g], md.rf_daily) if (lab == g).sum() >= config.REGIME_MIN_DAYS else None)
                 for g in ("bull", "bear", "sideways")}

    charts = []

    def add(cid, title, how, fig, note=""):
        if fig is not None:
            charts.append({"id": cid, "title": title, "how": how, "note": note, "fig": _fig_json(fig)})

    add("funnel", "01 // SURVIVAL FUNNEL", "Each bar is how many strategies were still alive after that test; most die early.",
        chart_funnel(ev))
    add("cloud", "02 // OVERFITTING CLOUD", "Each dot is a strategy. Dots far below the dashed y = x line looked great in-sample and collapsed out-of-sample.",
        chart_cloud(ranked))
    add("hist", "03 // SHARPE DISTRIBUTION: IN-SAMPLE vs OUT-OF-SAMPLE", "If the orange (out-of-sample) hill sits left of the blue one, backtests were flattering.",
        chart_hist(ranked))
    add("equity", "04 // EQUITY CURVES: TOP STRATEGIES vs BENCHMARK", "Growth of Rs 1 out-of-sample on a log scale; red bands = best strategy >10% below its peak; amber = sealed holdout year.",
        chart_equity(md, L, ranked, R, bench_r, ew_r))
    add("underwater", "05 // UNDERWATER CHART", "How far below its previous peak each line was on every day; deeper and longer is worse.",
        chart_underwater(md, L, R, bench_r, best, best_label))
    add("monthly", "06 // MONTHLY RETURNS HEATMAP", "Each cell is one month's net return of the best strategy; red = losing month.",
        chart_monthly(md, L, R, best))
    add("rolling", "07 // ROLLING 1-YEAR SHARPE", "Risk-adjusted return over the trailing year; a robust strategy stays above zero most of the time.",
        chart_rolling(md, L, R, bench_r, best, best_label))
    mc = ev.get("mc", {}).get(best)
    if mc:
        add("mc", "08 // MONTE CARLO FAN (10,000 PATHS)", "Bands show the range of 1-year outcomes from reshuffled history; below the red dotted line is a loss.",
            chart_mc(mc, best_label))
    if heat:
        add("param", "09 // PARAMETER STABILITY HEATMAP", "Sharpe for nearby parameter values (centre box = chosen); a smooth plateau is robust, a lone bright cell is luck.",
            chart_param_heat(heat))
    add("cost", "10 // COST STRESS", "Out-of-sample Sharpe at 1x, 2x and 3x Indian trading costs; survivors must still beat cash at 2x.",
        chart_cost(ranked))
    add("regime", "11 // REGIME PERFORMANCE", "Sharpe in bull, bear and sideways markets (Nifty 200-day trend and volatility).",
        chart_regime(ranked, bench_reg))
    add("family", "12 // FAMILY LEADERBOARD", "Share of each strategy family that survived every mandatory test.",
        chart_family(ranked, ev["family_wfo"], ev["family_pbo"]))
    add("corr", "13 // CORRELATION OF TOP STRATEGIES", "Daily out-of-sample return correlation; values near 1 mean they are really the same bet.",
        chart_corr(md, L, ranked, R))
    if ev.get("pbo"):
        add("pbo", "15 // PROBABILITY OF BACKTEST OVERFITTING (CSCV)", "For 12,870 ways of splitting history, where the in-sample winner ranked out-of-sample; left of the dashed line = below median.",
            chart_pbo(ev["pbo"]))
    add("decay", "16 // SELECTION DECAY BY FAMILY", "Blue = Sharpe of the best-looking backtest, orange = the same strategy later, teal = honest walk-forward re-selection.",
        chart_decay(ev["family_wfo"]))

    # layout: two cards per row, equity full width, no card left alone on a row
    order = ["funnel", "cloud", "hist", "family", "equity", "underwater", "monthly", "rolling", "mc",
             "param", "cost", "regime", "corr", "pbo", "decay"]
    charts.sort(key=lambda c: order.index(c["id"]) if c["id"] in order else 99)
    for c in charts:
        c["wide"] = c["id"] == "equity"
    pos = [n for n, c in enumerate(charts) if c["id"] == "equity"]
    if pos:
        after = charts[pos[0] + 1:]
        before = charts[:pos[0]]
        for seg in (before, after):
            if len(seg) % 2 == 1:
                seg[-1]["wide"] = True

    # leaderboard rows
    lb = []
    for i, row in ranked.head(config.LEADERBOARD_ROWS).iterrows():
        det = verdict["details"].get(i, {})
        o = det.get("oos", {})
        lb.append({
            "rank": int(row["rank"]), "id": row["id"], "family": FAMILY_LABELS.get(row["family"], row["family"]),
            "desc": row["description"], "verdict": row["verdict"],
            "composite": row["composite"], "oos_sharpe": row["oos_sharpe"], "is_sharpe": row["is_sharpe"],
            "dsr": row["dsr"], "holdout": row["holdout_sharpe"], "cagr": o.get("cagr"), "max_dd": o.get("max_dd"),
            "alpha": o.get("alpha"), "beta": o.get("beta"), "win_rate": o.get("win_rate"),
            "pf": o.get("profit_factor"), "trades": int(row["n_trades_oos"]), "sh2x": row["sharpe_2x"],
            "stab": row["stability_ratio"], "ploss": row["mc_prob_loss"], "failed": row["failed_tests"].replace(";", ", "),
        })
    reports = [{"id": ranked.at[i, "id"], "verdict": ranked.at[i, "verdict"], "text": verdict["narratives"][i]}
               for i in ranked.index[:10] if i in verdict["narratives"]]
    fam_rows = []
    for f, w in ev["family_wfo"].items():
        fam_rows.append({"family": FAMILY_LABELS.get(f, "All strategies"), "n": w["n"], "survivors": w["survivors"],
                         "is_best_is": w["is_best_is_sharpe"], "is_best_oos": w["is_best_oos_sharpe"],
                         "wfo": w["wfo_oos_sharpe"], "pbo": ev["family_pbo"].get(f, (ev.get("pbo") or {}).get("pbo") if f == "ALL" else None)})

    k = summary["kpis"]
    kpi_tiles = [
        {"label": "STRATEGIES TESTED", "value": k["strategies_tested"], "dec": 0, "suffix": "", "sub": f"{k['backtests_run']:,} backtests incl. stress & neighbours"},
        {"label": "ROWS OF DATA", "value": round(k["rows_crore"], 3), "dec": 3, "suffix": " cr", "sub": f"{k['rows_of_data']:,} rows ({k['rows_lakh']:.1f} lakh)"},
        {"label": "BAR-EVALUATIONS", "value": round(k["bar_evaluations_crore"], 1), "dec": 1, "suffix": " cr", "sub": f"{k['bar_evaluations']:,} strategy x stock x day"},
        {"label": "SURVIVORS", "value": k["survivors"], "dec": 0, "suffix": "", "sub": f"survival rate {k['survival_rate_pct']:.2f}%",
         "tone": "good" if k["survivors"] else "bad"},
        {"label": "SURVIVAL RATE", "value": round(k["survival_rate_pct"], 2), "dec": 2, "suffix": "%", "sub": "passed all 4 mandatory tests"},
        {"label": "BEST OOS SHARPE", "value": round(k["best_oos_sharpe"], 2), "dec": 2, "suffix": "",
         "sub": f"{k['best_oos_sharpe_id']}{'' if k['survivors'] else ' (REJECTED)'} vs bench {k['benchmark_oos_sharpe']:.2f}"},
        {"label": "BEST vs " + md.bench_name.upper() + " (CAGR)", "value": round(100 * (k["best_vs_benchmark_cagr_diff"] or 0), 2), "dec": 2,
         "suffix": " pp", "sub": f"OOS CAGR {_fmt(k['best_oos_cagr'], 'pct')} vs {_fmt(k['benchmark_oos_cagr'], 'pct')}",
         "tone": "good" if (k["best_vs_benchmark_cagr_diff"] or 0) > 0 else "bad"},
        {"label": "PROB. BACKTEST OVERFIT", "value": round(100 * (k["pbo"] or 0), 1), "dec": 1, "suffix": "%", "sub": "CSCV, 12,870 splits"},
    ]
    env = Environment(loader=FileSystemLoader(os.path.dirname(os.path.abspath(__file__))),
                      autoescape=select_autoescape(["html"]))
    tpl = env.get_template("template.html")
    payload = {"charts": [{"id": c["id"], "fig": c["fig"]} for c in charts], "kpis": kpi_tiles, "leaderboard": lb}
    js = json.dumps(_nanfix(payload))
    html = tpl.render(
        s=summary, k=k, charts=charts, kpis=kpi_tiles, leaderboard=lb, reports=reports, fam_rows=fam_rows,
        fmt=_fmt, payload_json=js.replace("</", "<\\/"), plotly_js=get_plotlyjs(), cfg=config,
        best_label=best_label, sim=(summary["data_source"] == "SIMULATED"), bench_name=md.bench_name,
        labels=FAMILY_LABELS,
    )
    path = os.path.join(out_dir, "dashboard.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return path


def _nanfix(o):
    if isinstance(o, dict):
        return {k: _nanfix(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_nanfix(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o
