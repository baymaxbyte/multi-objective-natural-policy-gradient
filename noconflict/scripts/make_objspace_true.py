"""Honest objective-space figure: per-seed finals + analytic Pareto front.

Overlays the env's known analytic front (if available) and the
linear-scalarization sweep front, and scatters per-seed final policies instead
of only the (possibly non-achievable) seed mean.

    python3 scripts/make_objspace_true.py --env deep-sea-treasure-concave-v0 \\
        --runs results/paper/<env>/runs.csv --front results/paper/<env>/pareto_front.csv \\
        --outdir figures/paper/<env>
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import mo_gymnasium as mo

from analysis.results import load_runs, load_front
from analysis.figures import plot_objective_space_true


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--front", default=None)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--reference", choices=["linear", "analytic", "empirical"],
                    default="linear",
                    help="reference front: linear sweep (default), env analytic, or empirical")
    args = ap.parse_args()

    runs = load_runs(args.runs)
    objectives = sorted(runs["objective"].unique())

    linear_front = None
    if args.front and os.path.exists(args.front):
        f = load_front(args.front)
        if set(objectives) <= set(f.columns):
            linear_front = f[objectives].to_numpy()

    analytic = None
    label = "Pareto front (analytic)"
    if args.reference == "analytic":
        try:
            u = mo.make(args.env).unwrapped
            if hasattr(u, "pareto_front"):
                analytic = np.asarray(u.pareto_front(gamma=1.0), dtype=float)
        except Exception as e:
            print("no analytic front:", repr(e)[:80])
    elif args.reference == "empirical":
        from analysis.metrics import final_returns, nondominated_mask
        pts = final_returns(runs)[objectives].to_numpy(dtype=float)
        if linear_front is not None and len(linear_front):
            pts = np.vstack([pts, linear_front])
        analytic = pts[nondominated_mask(pts)]
        label = "empirical Pareto front (all runs)"
    # reference == "linear": leave analytic=None so only the dashed linear
    # sweep front is drawn (the paper's / senior's reference for expected returns)

    os.makedirs(args.outdir, exist_ok=True)
    out = os.path.join(args.outdir, "objective_space_true.png")
    plot_objective_space_true(runs, out, objectives, analytic_front=analytic,
                              linear_front=linear_front, analytic_label=label)
    print("wrote", out, "| front:", label,
          None if analytic is None else analytic.shape)


if __name__ == "__main__":
    main()
