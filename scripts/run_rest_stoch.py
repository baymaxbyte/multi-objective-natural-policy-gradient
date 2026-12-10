"""Finish the stochastic-eval set: mirrored + fishwood (dst-v0 & concave already
done in results/paper_stoch/). Same settings: raw-K, STOCHASTIC eval, n_eval=100,
env seeded. Reference front per env (mirrored's linear sweep collapses, so use
its analytic front there).
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
JOBS = [("deep-sea-treasure-mirrored-v0", "analytic"), ("fishwood-v0", "linear")]


def run(cmd):
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    t0 = time.time()
    for env, ref in JOBS:
        rdir = f"results/paper_stoch/{env}"
        fdir = f"figures/paper_stoch/{env}"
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
