"""Train the 3 methods (and the linear-scalarization sweep) on a MO-Gym env.

Writes:
  <outdir>/runs.csv          long schema for analysis (main 3-method comparison)
  <outdir>/pareto_front.csv  reference front from the linear-scalarization sweep

Examples:
  # quick smoke test
  python3 scripts/run_experiments.py --mode all --seeds 2 --total-steps 20000 \
      --sweep-weights 5 --sweep-seeds 2 --outdir results/smoke
  # full run
  python3 scripts/run_experiments.py --mode all --seeds 10 --total-steps 150000 \
      --sweep-weights 9 --sweep-seeds 5 --outdir results/dst
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from training.envs import make_env, DiscreteEncoder, n_objectives
from training.policy import TabularSoftmaxPolicy
from training.scalarization import Sum, MaxMin, Nash, Fixed
from training.trainer import Trainer
from analysis.results import RUN_COLUMNS
from analysis.metrics import nondominated_mask


def default_cfg(total_steps, eval_interval, n_eval):
    return dict(total_steps=total_steps, eval_interval=eval_interval, n_eval=n_eval,
                batch_steps=2000, lr=0.3, v_lr=0.1, ent_coef=0.1,
                ent_anneal_frac=0.7, gamma=0.99, max_ep_len=200, stat_ema=0.1,
                standardize_adv=True)


def run_one(env_id, method, factory, seed, cfg):
    env = make_env(env_id)
    enc = DiscreteEncoder(env.observation_space)
    k = n_objectives(env)
    rng = np.random.default_rng(seed)
    policy = TabularSoftmaxPolicy(enc.n_states, env.action_space.n, rng)
    trainer = Trainer(env, enc, policy, factory(k), k, cfg, rng, method, env_id, seed)
    rows = trainer.train()
    env.close()
    return rows, trainer.final_J


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default="deep-sea-treasure-v0")
    ap.add_argument("--mode", choices=["main", "sweep", "all"], default="all")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--total-steps", type=int, default=150000)
    ap.add_argument("--eval-interval", type=int, default=5000)
    ap.add_argument("--n-eval", type=int, default=20)
    ap.add_argument("--sweep-weights", type=int, default=9)
    ap.add_argument("--sweep-seeds", type=int, default=5)
    ap.add_argument("--outdir", default="results/dst")
    ap.add_argument("--raw-adv", action="store_true",
                    help="use raw (unstandardized) advantages for K (paper-faithful)")
    ap.add_argument("--greedy-eval", action="store_true",
                    help="evaluate the greedy (deterministic) policy (achievable points)")
    ap.add_argument("--ent-coef", type=float, default=0.1,
                    help="entropy regularization coefficient (exploration)")
    ap.add_argument("--ent-anneal", type=float, default=0.7,
                    help="fraction of training over which entropy anneals to 0")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    cfg = default_cfg(args.total_steps, args.eval_interval, args.n_eval)
    cfg["standardize_adv"] = not args.raw_adv
    cfg["eval_greedy"] = args.greedy_eval
    cfg["ent_coef"] = args.ent_coef
    cfg["ent_anneal_frac"] = args.ent_anneal
    methods = {
        "Sum":     lambda k: Sum(),
        "Max-min": lambda k: MaxMin(),
        "Nash":    lambda k: Nash(),
    }

    t0 = time.time()
    if args.mode in ("main", "all"):
        rows = []
        for m, fac in methods.items():
            for sd in range(args.seeds):
                r, _ = run_one(args.env, m, fac, sd, cfg)
                rows += r
                print(f"[main] {m:10s} seed {sd:2d}  ({time.time() - t0:5.0f}s)",
                      flush=True)
        pd.DataFrame(rows, columns=RUN_COLUMNS).to_csv(
            os.path.join(args.outdir, "runs.csv"), index=False)
        print("wrote runs.csv", flush=True)

    if args.mode in ("sweep", "all"):
        finals = []
        for wi, lam in enumerate(np.linspace(0.0, 1.0, args.sweep_weights)):
            for sd in range(args.sweep_seeds):
                fac = (lambda k, lam=lam: Fixed([lam, 1.0 - lam]))
                _, fJ = run_one(args.env, f"sweep{lam:.2f}", fac,
                                1000 + wi * 17 + sd, cfg)
                finals.append(fJ)
            print(f"[sweep] w=({lam:.2f},{1 - lam:.2f})  ({time.time() - t0:5.0f}s)",
                  flush=True)
        finals = np.asarray(finals)
        front = finals[nondominated_mask(finals)]
        front = front[np.argsort(front[:, 0])]
        pd.DataFrame({"env": args.env, "J1": front[:, 0], "J2": front[:, 1]}).to_csv(
            os.path.join(args.outdir, "pareto_front.csv"), index=False)
        print(f"wrote pareto_front.csv ({len(front)} nondominated points)", flush=True)

    print(f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
