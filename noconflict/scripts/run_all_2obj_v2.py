"""Improved pass across all tabular 2-objective envs:
raw-K (paper-faithful) + greedy eval + env seeding + stronger exploration.

Outputs to results/paper_v2/<env>/ and figures/paper_v2/<env>/ (originals kept).
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable

ENVS = [
    "deep-sea-treasure-v0",
    "deep-sea-treasure-concave-v0",
    "deep-sea-treasure-mirrored-v0",
    "fishwood-v0",
]


def run(cmd):
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    t0 = time.time()
    for env in ENVS:
        rdir = f"results/paper_v2/{env}"
        fdir = f"figures/paper_v2/{env}"
        print(f"\n######## {env} ########", flush=True)
        run([PY, "scripts/run_experiments.py", "--mode", "all", "--env", env,
             "--seeds", "10", "--total-steps", "150000", "--eval-interval", "5000",
             "--n-eval", "20", "--sweep-weights", "9", "--sweep-seeds", "5",
             "--raw-adv", "--greedy-eval", "--ent-coef", "0.3", "--ent-anneal", "1.0",
             "--outdir", rdir])
        run([PY, "scripts/make_figures.py", "--runs", f"{rdir}/runs.csv",
             "--front", f"{rdir}/pareto_front.csv", "--outdir", fdir])
        run([PY, "scripts/make_objspace_true.py", "--env", env,
             "--runs", f"{rdir}/runs.csv", "--front", f"{rdir}/pareto_front.csv",
             "--outdir", fdir])
        print(f"######## {env} done ({time.time() - t0:.0f}s) ########", flush=True)
    print(f"\nALL DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
