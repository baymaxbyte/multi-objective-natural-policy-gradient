"""Generate a raw-vs-normalized final-criteria comparison figure.

Writes <outdir>/final_criteria_raw_vs_norm.png (+ .csv) and leaves the original
final_criteria.png untouched.

    python3 scripts/make_criteria_comparison.py \\
        --runs results/dst/runs.csv --front results/dst/pareto_front.csv \\
        --outdir figures/dst
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.results import load_runs, load_front
from analysis.figures import plot_criteria_raw_vs_norm


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="results/dst/runs.csv")
    ap.add_argument("--front", default="results/dst/pareto_front.csv")
    ap.add_argument("--outdir", default="figures/dst")
    args = ap.parse_args()

    runs = load_runs(args.runs)
    front = load_front(args.front) if os.path.exists(args.front) else None
    objectives = sorted(runs["objective"].unique())

    os.makedirs(args.outdir, exist_ok=True)
    out_png = os.path.join(args.outdir, "final_criteria_raw_vs_norm.png")
    summary = plot_criteria_raw_vs_norm(runs, front, out_png, objectives)
    out_csv = os.path.join(args.outdir, "final_criteria_raw_vs_norm.csv")
    summary.to_csv(out_csv, index=False)

    print(summary.to_string(index=False))
    print(f"\nwrote {out_png}\nwrote {out_csv}")


if __name__ == "__main__":
    main()
