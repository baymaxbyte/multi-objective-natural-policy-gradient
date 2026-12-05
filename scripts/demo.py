"""End-to-end demo on SYNTHETIC data: builds the three main-results artifacts.

Run from the repo root:

    python3 scripts/demo.py

Writes fake logs to results/synthetic/ and figures to figures/synthetic/, and
prints the final-criteria table. Use this to sanity-check the analysis before
real runs exist; it is NOT a result.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.results import synthetic_runs
from analysis.figures import generate_all

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    runs, front, objectives = synthetic_runs(seeds=8)

    res_dir = os.path.join(ROOT, "results", "synthetic")
    fig_dir = os.path.join(ROOT, "figures", "synthetic")
    os.makedirs(res_dir, exist_ok=True)
    runs.to_csv(os.path.join(res_dir, "runs.csv"), index=False)
    front.to_csv(os.path.join(res_dir, "pareto_front.csv"), index=False)

    summary, per_seed, bounds = generate_all(
        runs, front, fig_dir, objectives=objectives, note="  [SYNTHETIC]")

    print("Normalization bounds (per objective, min..max):")
    for o, (lo, hi) in bounds.items():
        print(f"  {o}: {lo:8.2f} .. {hi:8.2f}")

    print("\nFinal scalar criteria (normalized returns, mean +/- 95% CI):")
    mean = summary.pivot(index="method", columns="criterion", values="mean")
    ci = summary.pivot(index="method", columns="criterion", values="ci")
    for mth in mean.index:
        print(f"  {mth:22s} "
              f"sumJ={mean.loc[mth, 'sum']:.3f}+/-{ci.loc[mth, 'sum']:.3f}  "
              f"minJ={mean.loc[mth, 'min']:.3f}+/-{ci.loc[mth, 'min']:.3f}  "
              f"sumlogJ={mean.loc[mth, 'sumlog']:.3f}+/-{ci.loc[mth, 'sumlog']:.3f}")

    print(f"\nWrote figures to {fig_dir}/ and data to {res_dir}/")


if __name__ == "__main__":
    main()
