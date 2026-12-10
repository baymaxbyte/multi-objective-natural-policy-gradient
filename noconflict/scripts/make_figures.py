"""Generate the three main-results artifacts from real run logs.

    python3 scripts/make_figures.py --runs results/runs.csv \\
        [--front results/pareto_front.csv] --outdir figures/

See analysis/results.py for the expected CSV schema.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.results import load_runs, load_front
from analysis.figures import generate_all


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="runs CSV (long schema)")
    ap.add_argument("--front", default=None, help="optional Pareto-front CSV (2-obj)")
    ap.add_argument("--outdir", default="figures", help="output directory")
    ap.add_argument("--at-step", type=int, default=None,
                    help="score 'final' criteria at the last checkpoint <= this step")
    ap.add_argument("--eps", type=float, default=1e-3,
                    help="floor for the log criterion after normalization")
    ap.add_argument("--ci", choices=["t", "normal", "bootstrap"], default="t",
                    help="confidence-interval method across seeds")
    args = ap.parse_args()

    runs = load_runs(args.runs)
    front = load_front(args.front) if args.front else None
    summary, _, bounds = generate_all(runs, front, args.outdir,
                                      at_step=args.at_step, eps=args.eps,
                                      ci_method=args.ci)
    print(summary.to_string(index=False))
    print(f"\nWrote figures + final_criteria.csv to {args.outdir}/")


if __name__ == "__main__":
    main()
