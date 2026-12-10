"""Paper-faithful re-run of the deep-sea-treasure envs:
raw-K + STOCHASTIC eval (matches Ji = E[return of pi_theta]) + more eval
episodes to de-noise + linear-scalarization reference front + per-seed figure.

No --greedy-eval (stochastic is the paper-faithful choice); env is seeded for
reproducibility. Outputs to results/paper_stoch/<env>/ and figures/paper_stoch/.
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
ENVS = ["deep-sea-treasure-v0", "deep-sea-treasure-concave-v0"]


def run(cmd):
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    t0 = time.time()
    for env in ENVS:
        rdir = f"results/paper_stoch/{env}"
        fdir = f"figures/paper_stoch/{env}"
        print(f"\n######## {env} ########", flush=True)
        run([PY, "scripts/run_experiments.py", "--mode", "all", "--env", env,
             "--seeds", "10", "--total-steps", "150000", "--eval-interval", "5000",
             "--n-eval", "100", "--sweep-weights", "9", "--sweep-seeds", "5",
             "--raw-adv", "--outdir", rdir])           # stochastic eval (no --greedy-eval)
        run([PY, "scripts/make_figures.py", "--runs", f"{rdir}/runs.csv",
             "--front", f"{rdir}/pareto_front.csv", "--outdir", fdir])
        run([PY, "scripts/make_objspace_true.py", "--env", env,
             "--runs", f"{rdir}/runs.csv", "--front", f"{rdir}/pareto_front.csv",
             "--outdir", fdir, "--reference", "linear"])
        print(f"######## {env} done ({time.time() - t0:.0f}s) ########", flush=True)
    print(f"\nALL DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
