"""Per-seed trade-off check for the Sum rule: plain (no-conflict) vs original
constrained, on the two envs where Sum moved. For each matched seed, classify
whether plain Pareto-dominates, is dominated, or trades off vs constrained.
"""
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from analysis.metrics import final_returns  # noqa: E402

ENVS = ["deep-sea-treasure-v0", "deep-sea-treasure-concave-v0"]


def sum_finals(path):
    fw = final_returns(pd.read_csv(path))
    s = fw[fw["method"] == "Sum"].sort_values("seed")
    return s[["seed", "J1", "J2"]].to_numpy()


for env in ENVS:
    pl = sum_finals(os.path.join(REPO, "noconflict", "results", env, "runs.csv"))
    co = sum_finals(os.path.join(REPO, "results", "paper_stoch", env, "runs.csv"))
    print(f"\n==== {env}: Sum per seed (plain vs constrained) ====")
    print(f"{'seed':>4} {'plain (J1,J2)':>20} {'constr (J1,J2)':>20}  verdict")
    tally = {"trade-off": 0, "plain dominates": 0, "plain dominated": 0, "equal": 0}
    for (s, p1, p2), (_, c1, c2) in zip(pl, co):
        dj1, dj2 = p1 - c1, p2 - c2
        if abs(dj1) < 1e-9 and abs(dj2) < 1e-9:
            v = "equal"
        elif dj1 >= 0 and dj2 >= 0:
            v = "plain dominates"
        elif dj1 <= 0 and dj2 <= 0:
            v = "plain dominated"
        else:
            v = "trade-off"
        tally[v] += 1
        print(f"{int(s):>4} {f'({p1:.1f}, {p2:.1f})':>20} {f'({c1:.1f}, {c2:.1f})':>20}  {v}")
    print("  tally:", tally)
