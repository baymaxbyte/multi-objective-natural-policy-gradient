"""The three "main results" figures/table for the MORL study."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

from .metrics import aggregate_curves, final_criteria_table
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


def plot_objective_space(runs, out_path, objectives, colors, front=None, note=""):
    """Each method traces (J0, J1) over checkpoints; dashed reference front."""
    if len(objectives) != 2:
        raise ValueError("objective-space plot requires exactly 2 objectives")
    o0, o1 = objectives
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    if front is not None and {o0, o1} <= set(front.columns):
        f = front.sort_values(o0)
        ax.plot(f[o0], f[o1], "k--", lw=1.6,
                label="Pareto front (lin. scalarization)")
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
