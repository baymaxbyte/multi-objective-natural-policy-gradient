"""Run the paper-faithful (raw-K) study on every tabular-compatible
2-objective MO-Gymnasium env, then build all figures per env.

Outputs: results/paper/<env>/ and figures/paper/<env>/.
Reuses the tested run_experiments / make_figures / make_criteria_comparison
scripts via subprocess so behavior is identical to a manual run.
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
        rdir = f"results/paper/{env}"
        fdir = f"figures/paper/{env}"
        t = time.time()
        print(f"\n######## {env} ########", flush=True)
        run([PY, "scripts/run_experiments.py", "--mode", "all", "--env", env,
             "--seeds", "10", "--total-steps", "150000", "--eval-interval", "5000",
             "--n-eval", "20", "--sweep-weights", "9", "--sweep-seeds", "5",
             "--raw-adv", "--outdir", rdir])
        run([PY, "scripts/make_figures.py", "--runs", f"{rdir}/runs.csv",
             "--front", f"{rdir}/pareto_front.csv", "--outdir", fdir])
        run([PY, "scripts/make_criteria_comparison.py", "--runs", f"{rdir}/runs.csv",
             "--front", f"{rdir}/pareto_front.csv", "--outdir", fdir])
        print(f"######## {env} done in {time.time() - t:.0f}s ########", flush=True)
    print(f"\nALL DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
