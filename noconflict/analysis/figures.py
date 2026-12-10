"""The three "main results" figures/table for the MORL study."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

from .metrics import (aggregate_curves, final_criteria_table, final_returns,
                      objective_bounds, normalize, scalar_criteria, mean_ci)
from .results import front_points

_CRIT_LABELS = {"sum": r"$\sum_i J_i$",
                "min": r"$\min_i J_i$",
                "sumlog": r"$\sum_i \log J_i$"}


def method_colors(methods):
    """Stable method -> color map (sorted order), shared across all figures."""
    palette = plt.get_cmap("tab10").colors
    return {m: palette[i % len(palette)]
            for i, m in enumerate(sorted(set(methods)))}


def plot_learning_curves(agg, out_path, objectives, colors, note=""):
    """One panel per objective: mean J vs env steps, with a CI band per method."""
    methods = sorted(agg["method"].unique())
    fig, axes = plt.subplots(1, len(objectives),
                             figsize=(5.2 * len(objectives), 4.2), squeeze=False)
    for ax, obj in zip(axes[0], objectives):
        for mth in methods:
            d = agg[(agg.objective == obj) & (agg.method == mth)].sort_values("step")
            if d.empty:
                continue
            ax.plot(d.step, d["mean"], label=mth, color=colors[mth], lw=1.8)
            ax.fill_between(d.step, d["mean"] - d["ci"], d["mean"] + d["ci"],
                            color=colors[mth], alpha=0.18, linewidth=0)
        ax.set_title(f"Objective {obj}")
        ax.set_xlabel("Environment steps")
        ax.set_ylabel(f"$J$ ({obj})")
        ax.grid(alpha=0.3)
    axes[0][0].legend(frameon=False, fontsize=9)
    fig.suptitle("Per-objective learning curves (mean $\\pm$ 95% CI)" + note)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_objective_space(runs, out_path, objectives, colors, front=None, note="",
                         front_label="Pareto front (lin. scalarization)"):
    """Each method traces (J0, J1) over checkpoints; dashed reference front."""
    if len(objectives) != 2:
        raise ValueError("objective-space plot requires exactly 2 objectives")
    o0, o1 = objectives
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    if front is not None and {o0, o1} <= set(front.columns):
        f = front.sort_values(o0)
        ax.plot(f[o0], f[o1], "k--", lw=1.6, label=front_label)
    for mth in sorted(runs["method"].unique()):
        g = runs[runs.method == mth]
        xs, ys = [], []
        for s in np.sort(g["step"].unique()):
            gs = g[g.step == s]
            xs.append(gs.loc[gs.objective == o0, "J"].mean())
            ys.append(gs.loc[gs.objective == o1, "J"].mean())
        ax.plot(xs, ys, "-o", ms=3, lw=1.5, color=colors[mth], label=mth)
        ax.scatter([xs[-1]], [ys[-1]], marker="*", s=180,
                   color=colors[mth], edgecolor="k", zorder=5)
    ax.set_xlabel(f"$J$ ({o0})")
    ax.set_ylabel(f"$J$ ({o1})")
    ax.set_title("Path through objective space ($\\star$ = final)" + note)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_final_criteria(summary, out_path, colors, note=""):
    """Grouped bars: one panel per criterion, one bar per method, CI error bars."""
    methods = sorted(summary["method"].unique())
    crits = ["sum", "min", "sumlog"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), squeeze=False)
    for ax, crit in zip(axes[0], crits):
        d = summary[summary.criterion == crit].set_index("method").reindex(methods)
        x = np.arange(len(methods))
        ax.bar(x, d["mean"], yerr=d["ci"], capsize=4,
               color=[colors[m] for m in methods])
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=18, ha="right", fontsize=9)
        ax.set_title(_CRIT_LABELS[crit])
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Final scalar criteria -- normalized returns (mean $\\pm$ 95% CI)"
                 + note)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_all(runs, front, outdir, objectives=None, at_step=None, eps=1e-3,
                 confidence=0.95, ci_method="t", note=""):
    """Produce all three artifacts + the criteria CSV into ``outdir``."""
    os.makedirs(outdir, exist_ok=True)
    objectives = objectives or sorted(runs["objective"].unique())
    colors = method_colors(runs["method"].unique())

    agg = aggregate_curves(runs, confidence, ci_method)
    plot_learning_curves(agg, os.path.join(outdir, "learning_curves.png"),
                         objectives, colors, note)

    if len(objectives) == 2:
        plot_objective_space(runs, os.path.join(outdir, "objective_space.png"),
                             objectives, colors, front, note)

    summary, per_seed, bounds = final_criteria_table(
        runs, objectives, at_step=at_step, eps=eps,
        extra_points=front_points(front, objectives),
        confidence=confidence, ci_method=ci_method)
    summary.to_csv(os.path.join(outdir, "final_criteria.csv"), index=False)
    plot_final_criteria(summary, os.path.join(outdir, "final_criteria.png"),
                        colors, note)
    return summary, per_seed, bounds


def plot_criteria_raw_vs_norm(runs, front, out_path, objectives, colors=None,
                              at_step=None, eps=1e-3, confidence=0.95,
                              ci_method="t", note=""):
    """Side-by-side raw (top) vs normalized (bottom) final criteria.

    Top row grounds the figure in the actual returns so it reconciles with the
    raw learning-curve / objective-space plots; bottom row is the normalized
    view (per-objective min-max over finals + front; log on [eps, 1]) matching
    the original final_criteria figure. The Sum/min columns are aligned top vs
    bottom so the raw-vs-normalized ranking flip (e.g. Max-min on min) is direct.

    Returns a tidy summary DataFrame. Does not touch the original figure.
    """
    methods = sorted(runs["method"].unique())
    if colors is None:
        colors = method_colors(methods)
    fw = final_returns(runs, at_step)
    bounds = objective_bounds(fw, objectives, front_points(front, objectives))

    raw_sum = {m: [] for m in methods}
    raw_min = {m: [] for m in methods}
    raw_obj = {m: {o: [] for o in objectives} for m in methods}
    n_sum = {m: [] for m in methods}
    n_min = {m: [] for m in methods}
    n_log = {m: [] for m in methods}
    for _, row in fw.iterrows():
        m = row["method"]
        jraw = np.array([row[o] for o in objectives], dtype=float)
        raw_sum[m].append(float(jraw.sum()))
        raw_min[m].append(float(jraw.min()))
        for o in objectives:
            raw_obj[m][o].append(float(row[o]))
        jn = [normalize(row[o], *bounds[o]) for o in objectives]
        c = scalar_criteria(jn, eps)
        n_sum[m].append(c["sum"])
        n_min[m].append(c["min"])
        n_log[m].append(c["sumlog"])

    x = np.arange(len(methods))

    def _bars(ax, data, title):
        means = [mean_ci(data[m], confidence, ci_method)[0] for m in methods]
        cis = [mean_ci(data[m], confidence, ci_method)[1] for m in methods]
        ax.bar(x, means, yerr=cis, capsize=4, color=[colors[m] for m in methods])
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=18, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, axis="y")

    fig, ax = plt.subplots(2, 3, figsize=(13.5, 8))

    # top-left: raw per-objective final returns (grouped bars)
    a = ax[0, 0]
    width = 0.8 / len(objectives)
    for j, o in enumerate(objectives):
        means = [mean_ci(raw_obj[m][o], confidence, ci_method)[0] for m in methods]
        cis = [mean_ci(raw_obj[m][o], confidence, ci_method)[1] for m in methods]
        a.bar(x + (j - (len(objectives) - 1) / 2) * width, means, width,
              yerr=cis, capsize=3, label=f"$J$ ({o})")
    a.axhline(0, color="k", lw=0.6)
    a.set_xticks(x)
    a.set_xticklabels(methods, rotation=18, ha="right", fontsize=8)
    a.set_title("raw: final per-objective return", fontsize=10)
    a.legend(fontsize=8, frameon=False)
    a.grid(alpha=0.3, axis="y")

    _bars(ax[0, 1], raw_sum, r"raw: $\sum_i J_i$")
    _bars(ax[0, 2], raw_min, r"raw: $\min_i J_i$  (lower = more negative time)")
    _bars(ax[1, 0], n_log, r"normalized: $\sum_i \log \tilde J_i$")
    _bars(ax[1, 1], n_sum, r"normalized: $\sum_i \tilde J_i$")
    _bars(ax[1, 2], n_min, r"normalized: $\min_i \tilde J_i$")

    fig.suptitle(
        "Final criteria: raw (top) vs normalized (bottom)" + note
        + "\nnormalization: per-objective min-max over (finals + front), "
        r"$\tilde J \in [0,1]$; log on $[\varepsilon,1]$",
        fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    rows = []
    for label, data in [("raw_sum", raw_sum), ("raw_min", raw_min),
                        ("norm_sum", n_sum), ("norm_min", n_min),
                        ("norm_sumlog", n_log)]:
        for m in methods:
            mn, hw, n = mean_ci(data[m], confidence, ci_method)
            rows.append(dict(method=m, metric=label, mean=mn, ci=hw, n=n))
    for o in objectives:
        for m in methods:
            mn, hw, n = mean_ci(raw_obj[m][o], confidence, ci_method)
            rows.append(dict(method=m, metric=f"raw_J_{o}", mean=mn, ci=hw, n=n))
    return pd.DataFrame(rows)


def plot_objective_space_true(runs, out_path, objectives, colors=None,
                              analytic_front=None, linear_front=None,
                              analytic_label="Pareto front (analytic)", note=""):
    """Honest objective-space view: per-seed final points (dots) + mean (star),
    with the env's analytic Pareto front overlaid (solid) and the
    linear-scalarization/convex-coverage front (dashed) for contrast.

    Unlike ``plot_objective_space`` (which draws only the seed-mean trajectory,
    a point that need not be achievable), this shows the full per-seed spread.
    """
    o0, o1 = objectives
    fw = final_returns(runs)
    methods = sorted(runs["method"].unique())
    if colors is None:
        colors = method_colors(methods)
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    if analytic_front is not None and len(analytic_front):
        af = np.asarray(analytic_front, dtype=float)
        af = af[np.argsort(af[:, 0])]
        ax.plot(af[:, 0], af[:, 1], "k-o", ms=4, lw=1.6, label=analytic_label)
    if linear_front is not None and len(linear_front):
        lf = np.asarray(linear_front, dtype=float)
        lf = lf[np.argsort(lf[:, 0])]
        ax.plot(lf[:, 0], lf[:, 1], "--", color="0.6", lw=1.3,
                label="linear-scalarization (convex cover)")
    for m in methods:
        # per-seed paths (faint) -- no seed-mean line/star, since a mean of
        # on-front points lies off a concave front by construction
        g = runs[runs.method == m]
        for _, gs_ in g.groupby("seed"):
            p = gs_.pivot_table(index="step", columns="objective", values="J").sort_index()
            ax.plot(p[o0].values, p[o1].values, "-", color=colors[m],
                    lw=0.8, alpha=0.2, zorder=2)
        # per-seed final policies (each an achievable point under greedy eval)
        d = fw[fw.method == m]
        ax.scatter(d[o0], d[o1], s=36, color=colors[m], alpha=0.8,
                   edgecolor="k", linewidth=0.4, zorder=4, label=m)
    ax.set_xlabel(f"$J$ ({o0})")
    ax.set_ylabel(f"$J$ ({o1})")
    ax.set_title("Per-seed paths (faint) and final policies (dots)" + note)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
