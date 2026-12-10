"""Recreate all deep-sea-treasure-v0 figures using the env's ANALYTIC Pareto
front as the reference (instead of the linear-scalarization sweep).

Source run: results/paper_stoch/deep-sea-treasure-v0 (raw-K, stochastic eval,
n_eval=100). Outputs to figures/v0_analytic/.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import mo_gymnasium as mo

from analysis.results import load_runs, front_points
from analysis.metrics import aggregate_curves, final_criteria_table
from analysis.figures import (method_colors, plot_learning_curves,
                              plot_objective_space, plot_objective_space_true,
                              plot_final_criteria)

ENV = "deep-sea-treasure-v0"
RUNS = "results/paper_stoch/deep-sea-treasure-v0/runs.csv"
OUT = "figures/v0_analytic"
NOTE = "  [analytic front]"


def main():
    runs = load_runs(RUNS)
    objectives = sorted(runs["objective"].unique())          # ["J1", "J2"]
    colors = method_colors(runs["method"].unique())
    os.makedirs(OUT, exist_ok=True)

    pf = np.asarray(mo.make(ENV).unwrapped.pareto_front(gamma=1.0), dtype=float)
    front = pd.DataFrame({objectives[0]: pf[:, 0], objectives[1]: pf[:, 1]})

    # 1) learning curves (no front)
    agg = aggregate_curves(runs)
    plot_learning_curves(agg, f"{OUT}/learning_curves.png", objectives, colors, NOTE)

    # 2) objective-space path (+ analytic front)
    plot_objective_space(runs, f"{OUT}/objective_space.png", objectives, colors,
                         front=front, note=NOTE,
                         front_label="Pareto front (analytic)")

    # 3) per-seed objective space (+ analytic front)
    plot_objective_space_true(runs, f"{OUT}/objective_space_true.png", objectives,
                              colors, analytic_front=pf, linear_front=None,
                              analytic_label="Pareto front (analytic)", note=NOTE)

    # 4) final criteria, normalized against finals ∪ analytic front
    summ, per, bounds = final_criteria_table(
        runs, objectives, extra_points=front_points(front, objectives))
    summ.to_csv(f"{OUT}/final_criteria.csv", index=False)
    plot_final_criteria(summ, f"{OUT}/final_criteria.png", colors, NOTE)

    print("normalization bounds (finals + analytic front):",
          {k: (round(v[0], 2), round(v[1], 2)) for k, v in bounds.items()})
    print("wrote figures to", OUT)


if __name__ == "__main__":
    main()
