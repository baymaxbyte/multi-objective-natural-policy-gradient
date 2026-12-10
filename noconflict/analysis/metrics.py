"""Statistics and scoring helpers for MORL result analysis.

Convention: every objective is *maximized* (higher ``J`` is better). A reward
such as a time penalty is stored as a negative number, so "improving" always
means "going up".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

_Z95 = 1.959963984540054  # normal quantile for a two-sided 95% interval


def mean_ci(values, confidence: float = 0.95, method: str = "t"):
    """Return ``(mean, half_width, n)`` for a 1-D sample.

    ``half_width`` is the radius of the confidence interval, so the band is
    ``[mean - half_width, mean + half_width]``. For the small seed counts
    typical in RL (5-10), the t-distribution (``method="t"``, default) is more
    honest than the normal approximation (``"normal"``). ``"bootstrap"`` uses a
    percentile bootstrap of the mean.
    """
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    n = int(v.size)
    if n == 0:
        return float("nan"), float("nan"), 0
    m = float(np.mean(v))
    if n < 2:
        return m, 0.0, n
    if method == "normal":
        hw = _Z95 * float(np.std(v, ddof=1)) / np.sqrt(n)
    elif method == "bootstrap":
        rng = np.random.default_rng(0)
        boot = rng.choice(v, size=(10000, n), replace=True).mean(axis=1)
        lo, hi = np.percentile(boot, [(1 - confidence) / 2 * 100,
                                      (1 + confidence) / 2 * 100])
        hw = float((hi - lo) / 2.0)
    else:  # "t"
        hw = float(stats.t.ppf(0.5 + confidence / 2.0, n - 1) * stats.sem(v))
    return m, float(hw), n


def aggregate_curves(runs: pd.DataFrame, confidence: float = 0.95,
                     method: str = "t") -> pd.DataFrame:
    """Per ``(env, method, objective, step)``: mean ``J`` and CI across seeds."""
    out = []
    for (env, mth, obj), g in runs.groupby(["env", "method", "objective"]):
        piv = g.pivot_table(index="step", columns="seed", values="J")
        for step, row in piv.iterrows():
            m, hw, n = mean_ci(row.to_numpy(), confidence, method)
            out.append(dict(env=env, method=mth, objective=obj, step=int(step),
                            mean=m, ci=hw, n=n))
    return (pd.DataFrame(out)
            .sort_values(["env", "method", "objective", "step"])
            .reset_index(drop=True))


def final_returns(runs: pd.DataFrame, at_step=None) -> pd.DataFrame:
    """Per ``(env, method, seed)``: the ``J`` vector at the final checkpoint.

    If ``at_step`` is given, use the last checkpoint ``<= at_step``. Returns a
    wide frame with one column per objective.
    """
    recs = []
    for (env, mth, seed), g in runs.groupby(["env", "method", "seed"]):
        steps = np.sort(g["step"].unique())
        if at_step is None:
            s = steps[-1]
        else:
            le = steps[steps <= at_step]
            s = le[-1] if le.size else steps[-1]
        gs = g[g["step"] == s]
        rec = dict(env=env, method=mth, seed=int(seed), step=int(s))
        for _, r in gs.iterrows():
            rec[r["objective"]] = float(r["J"])
        recs.append(rec)
    return pd.DataFrame(recs)


def objective_bounds(final_wide: pd.DataFrame, objectives, extra_points=None):
    """Per-objective ``(min, max)`` over pooled finals, optionally unioned with
    ``extra_points`` (e.g. the reference Pareto front) to anchor the scale."""
    bounds = {}
    for o in objectives:
        vals = final_wide[o].to_numpy(dtype=float)
        vals = vals[~np.isnan(vals)]
        if extra_points and o in extra_points:
            vals = np.concatenate([vals, np.asarray(extra_points[o], dtype=float)])
        lo, hi = float(np.min(vals)), float(np.max(vals))
        if hi <= lo:
            hi = lo + 1.0
        bounds[o] = (lo, hi)
    return bounds


def normalize(v, lo, hi):
    return float(np.clip((v - lo) / (hi - lo), 0.0, 1.0))


def scalar_criteria(j_norm, eps: float = 1e-3):
    """``sum``, ``min`` and ``sum-log`` of a normalized objective vector.

    Normalized values live in ``[0, 1]``; for the log criterion they are
    remapped to ``[eps, 1]`` so ``log`` is finite and the worst objective is
    penalized but never ``-inf``.
    """
    j = np.asarray(j_norm, dtype=float)
    j_log = eps + (1.0 - eps) * j
    return dict(sum=float(j.sum()), min=float(j.min()),
                sumlog=float(np.log(j_log).sum()))


def final_criteria_table(runs: pd.DataFrame, objectives, at_step=None,
                         eps: float = 1e-3, extra_points=None,
                         confidence: float = 0.95, ci_method: str = "t"):
    """Per-seed normalized criteria aggregated to mean +/- CI per method.

    Returns ``(summary_df, per_seed_df, bounds)``. Normalization is per-objective
    min-max over the pooled final per-seed returns (optionally unioned with
    ``extra_points``).
    """
    fw = final_returns(runs, at_step)
    bounds = objective_bounds(fw, objectives, extra_points)
    per = []
    for _, row in fw.iterrows():
        jn = [normalize(row[o], *bounds[o]) for o in objectives]
        per.append(dict(method=row["method"], seed=row["seed"],
                        **scalar_criteria(jn, eps)))
    per = pd.DataFrame(per)
    summ = []
    for mth, g in per.groupby("method"):
        for crit in ("sum", "min", "sumlog"):
            m, hw, n = mean_ci(g[crit].to_numpy(), confidence, ci_method)
            summ.append(dict(method=mth, criterion=crit, mean=m, ci=hw, n=n))
    return pd.DataFrame(summ), per, bounds


def nondominated_mask(points) -> np.ndarray:
    """Boolean mask of Pareto-optimal rows (maximization over all objectives)."""
    P = np.asarray(points, dtype=float)
    n = P.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            if np.all(P[j] >= P[i]) and np.any(P[j] > P[i]):
                keep[i] = False
                break
    return keep
