"""Compare the no-conflict (plain w=1) runs in noconflict/results/ against the
original constrained-Sum runs in results/paper_stoch/. Reports mean final
per-objective returns (J1, J2) per method, across 10 seeds, for all four envs.
"""
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from analysis.metrics import final_returns  # noqa: E402

ENVS = ["deep-sea-treasure-v0", "deep-sea-treasure-concave-v0",
        "deep-sea-treasure-mirrored-v0", "fishwood-v0"]
NOCON = os.path.join(REPO, "noconflict", "results")
ORIG = os.path.join(REPO, "results", "paper_stoch")


def finals(path):
    r = pd.read_csv(path)
    fw = final_returns(r)
    g = fw.groupby("method")[["J1", "J2"]].mean()
    return g


for env in ENVS:
    print(f"\n==== {env} ====")
    nc = finals(os.path.join(NOCON, env, "runs.csv"))
    og = finals(os.path.join(ORIG, env, "runs.csv"))
    print(f"{'method':9s} {'J1 (no-conf)':>13s} {'J1 (orig)':>11s}   "
          f"{'J2 (no-conf)':>13s} {'J2 (orig)':>11s}")
    for m in ["Sum", "Max-min", "Nash"]:
        n1, n2 = nc.loc[m, "J1"], nc.loc[m, "J2"]
        o1, o2 = og.loc[m, "J1"], og.loc[m, "J2"]
        flag = "  <-- CHANGED" if (abs(n1 - o1) > 1e-6 or abs(n2 - o2) > 1e-6) else ""
        print(f"{m:9s} {n1:13.3f} {o1:11.3f}   {n2:13.3f} {o2:11.3f}{flag}")
