"""Full re-run of all four tabular two-objective envs with the no-conflict
constraint REMOVED from the Sum rule (plain equal-weight w = 1).

Everything else matches the canonical results/paper_stoch settings so this is a
clean ablation: raw-K (unstandardized advantages), STOCHASTIC eval, n_eval=100,
10 seeds, 150k steps, 9x5 linear-scalarization sweep for the reference front.
The only difference vs paper_stoch is noconflict/training/scalarization.py:Sum.

Outputs (inside this folder): noconflict/results/<env>/ and noconflict/figures/<env>/.
Original code and results elsewhere in the repo are untouched.
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # noconflict/
PY = sys.executable
JOBS = [
    ("deep-sea-treasure-v0", "linear"),
    ("deep-sea-treasure-concave-v0", "linear"),
    ("deep-sea-treasure-mirrored-v0", "analytic"),   # linear sweep collapses here
    ("fishwood-v0", "linear"),
]


def run(cmd):
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    t0 = time.time()
    for env, ref in JOBS:
        rdir = f"results/{env}"
        fdir = f"figures/{env}"
        print(f"\n######## {env} (ref={ref}) ########", flush=True)
        run([PY, "scripts/run_experiments.py", "--mode", "all", "--env", env,
             "--seeds", "10", "--total-steps", "150000", "--eval-interval", "5000",
             "--n-eval", "100", "--sweep-weights", "9", "--sweep-seeds", "5",
             "--raw-adv", "--outdir", rdir])
        run([PY, "scripts/make_figures.py", "--runs", f"{rdir}/runs.csv",
             "--front", f"{rdir}/pareto_front.csv", "--outdir", fdir])
        run([PY, "scripts/make_objspace_true.py", "--env", env,
             "--runs", f"{rdir}/runs.csv", "--front", f"{rdir}/pareto_front.csv",
             "--outdir", fdir, "--reference", ref])
        print(f"######## {env} done ({time.time() - t0:.0f}s) ########", flush=True)
    print(f"\nALL DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
