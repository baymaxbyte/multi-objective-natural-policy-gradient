"""Results schema, I/O, and a synthetic generator for the MORL analysis.

RESULTS SCHEMA (long / tidy CSV -- one row per objective, per checkpoint, per seed)

    env        str    environment id, e.g. "deep-sea-treasure-v0"
    method     str    name of the method / algorithm
    seed       int    random seed of the run
    step       int    environment steps elapsed at this checkpoint
    objective  str    objective name or index (e.g. "J1", "treasure")
    J          float  evaluated return of that objective at this checkpoint
                      (averaged over evaluation rollouts). Higher is better.

Your training code should append one such row per objective every time it runs
an evaluation checkpoint. That is the only contract the analysis depends on.

PARETO-FRONT REFERENCE (wide CSV, for 2-objective tasks)

    env, <obj0>, <obj1>     e.g.  env, J1, J2

Each row is a point on the reference front, typically the final returns of a
linear-scalarization weight sweep (or a known analytic front).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RUN_COLUMNS = ["env", "method", "seed", "step", "objective", "J"]


def load_runs(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(RUN_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"results file {path} is missing columns: {sorted(missing)}")
    df["seed"] = df["seed"].astype(int)
    df["step"] = df["step"].astype(int)
    df["objective"] = df["objective"].astype(str)
    return df[RUN_COLUMNS]


def load_front(path) -> pd.DataFrame:
    return pd.read_csv(path)


def front_points(front, objectives):
    """Extract ``{objective: values}`` from a front frame, or ``None``."""
    if front is None:
        return None
    return {o: front[o].to_numpy(dtype=float)
            for o in objectives if o in front.columns}


def synthetic_runs(seeds: int = 8, steps=None):
    """Generate illustrative 2-objective runs for 3 methods + a reference front.

    Returns ``(runs_df, front_df, objectives)``. Trajectories rise from a common
    poor start toward method-specific endpoints that sit just inside a concave
    reference front, so all three deliverables are exercised. This is fake data
    for wiring/validation only -- it is NOT a result.
    """
    if steps is None:
        steps = np.arange(0, 1_000_001, 50_000)
    env = "deep-sea-treasure-v0"
    objectives = ["J1", "J2"]
    start = np.array([2.0, -60.0])
    # method -> (endpoint, tau, per-step noise sd)
    methods = {
        "MONPG (ours)":         (np.array([80.0, -25.0]), 2.5e5, np.array([3.0, 2.0])),
        "Linear scalarization": (np.array([122.0, -54.0]), 2.0e5, np.array([3.5, 2.0])),
        "Chebyshev":            (np.array([62.0, -24.0]), 3.0e5, np.array([3.0, 2.0])),
    }
    rows = []
    for mi, (mth, (end, tau, sd)) in enumerate(methods.items()):
        for seed in range(seeds):
            rng = np.random.default_rng(1000 * mi + seed)
            end_s = end + rng.normal(0, [4.0, 3.0])  # per-seed asymptote jitter
            for step in steps:
                frac = 1.0 - np.exp(-step / tau)
                j = start + (end_s - start) * frac + rng.normal(0, sd)
                for o, val in zip(objectives, j):
                    rows.append(dict(env=env, method=mth, seed=seed,
                                     step=int(step), objective=o, J=float(val)))
    runs = pd.DataFrame(rows, columns=RUN_COLUMNS)

    j1 = np.linspace(2.0, 128.0, 40)
    j2 = -60.0 * (j1 / 130.0) ** 2            # concave, decreasing trade-off
    front = pd.DataFrame({"env": env, "J1": j1, "J2": j2})
    return runs, front, objectives
