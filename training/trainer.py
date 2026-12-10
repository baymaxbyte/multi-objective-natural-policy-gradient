"""Tabular multi-objective natural-policy-gradient trainer (paper Sec. VI).

Per batch of on-policy episodes:
  1. Monte-Carlo per-objective returns-to-go G_i(s, a); per-objective value
     baseline V_i(s) (running) -> advantage A_i = G_i - V_i, standardized per
     objective by a running variance.
  2. Estimate the interaction matrix K_ij = mean_{s,a} A_i A_j  (PSD).
  3. The weight rule solves its small program on K for w* (Sum / Max-min /
     Nash / Fixed).
  4. Natural-gradient update for the tabular softmax policy along
     direction sum_i w*_i A_i(s, a), optionally normalized to a matched Fisher
     (KL) budget via sqrt(w*^T K w*); plus a decaying entropy term.

Evaluation runs ``n_eval`` stochastic rollouts every ``eval_interval`` env steps
and logs the *raw* per-objective return J (higher = better).
"""
from __future__ import annotations

import numpy as np


class Trainer:
    def __init__(self, env, encoder, policy, rule, n_obj, cfg, rng,
                 method, env_id, seed):
        self.env = env
        self.enc = encoder
        self.pi = policy
        self.rule = rule
        self.k = n_obj
        self.cfg = cfg
        self.rng = rng
        self.method = method
        self.env_id = env_id
        self.seed = seed

        self.V = np.zeros((encoder.n_states, n_obj))
        self.ret_var = np.ones(n_obj)
        self.final_J = np.zeros(n_obj)
        self._seeded = False

    def _rollout(self, greedy=False):
        env, enc, pi = self.env, self.enc, self.pi
        if not self._seeded:                    # seed the env once per run (reproducible)
            obs, _ = env.reset(seed=int(self.seed))
            self._seeded = True
        else:
            obs, _ = env.reset()
        s = enc.index(obs)
        traj = []
        raw = np.zeros(self.k)
        for _ in range(self.cfg["max_ep_len"]):
            a = pi.greedy(s) if greedy else pi.sample(s)
            obs, r, term, trunc, _ = env.step(a)
            r = np.asarray(r, dtype=float)
            traj.append((s, a, r))
            raw += r
            s = enc.index(obs)
            if term or trunc:
                break
        return traj, raw

    def _rtg(self, traj):
        g = np.zeros(self.k)
        out = []
        for s, a, r in reversed(traj):
            g = r + self.cfg["gamma"] * g
            out.append((s, a, g.copy()))
        out.reverse()
        return out

    def _evaluate(self):
        greedy = self.cfg.get("eval_greedy", False)
        rets = [self._rollout(greedy=greedy)[1] for _ in range(self.cfg["n_eval"])]
        return np.mean(rets, axis=0)

    def _record(self, step, J, rows):
        for i in range(self.k):
            rows.append(dict(env=self.env_id, method=self.method, seed=self.seed,
                             step=int(step), objective=f"J{i + 1}", J=float(J[i])))
        self.final_J = np.asarray(J, dtype=float)

    def _lr(self, step):
        # linear decay to 10% so a matched-KL step still converges
        prog = min(1.0, step / self.cfg["total_steps"])
        return self.cfg["lr"] * (1.0 - 0.9 * prog)

    def train(self):
        cfg = self.cfg
        S, A = self.pi.theta.shape
        rows = []
        step = 0
        self._record(step, self._evaluate(), rows)
        next_eval = cfg["eval_interval"]

        while step < cfg["total_steps"]:
            samples = []          # (s, a, adv_vec)  standardized advantages
            all_G = []
            visited = set()
            batch = 0
            while batch < cfg["batch_steps"]:
                traj, _ = self._rollout(greedy=False)
                step += len(traj)
                batch += len(traj)
                for s, a, g in self._rtg(traj):
                    self.V[s] += cfg["v_lr"] * (g - self.V[s])
                    all_G.append(g)
                    adv = g - self.V[s]
                    if cfg.get("standardize_adv", True):
                        adv = adv / (np.sqrt(self.ret_var) + 1e-8)
                    samples.append((s, a, adv))
                    visited.add(s)

            b = cfg["stat_ema"]
            self.ret_var = (1 - b) * self.ret_var + b * (np.asarray(all_G).var(axis=0) + 1e-8)

            # K_ij = mean_{s,a} A_i A_j  (PSD Gram matrix), then solve for w*
            Amat = np.asarray([av for _, _, av in samples])      # (N, m)
            K = (Amat.T @ Amat) / len(Amat)
            w = self.rule.weights(K)

            # matched-KL direction: normalize by sqrt(w^T K w)
            Ksym = 0.5 * (K + K.T)
            fisher_norm = float(w @ Ksym @ w)
            lr = self._lr(step)
            if fisher_norm > 1e-8:
                wdir = w / np.sqrt(fisher_norm)
                grad = np.zeros((S, A))
                cnt = np.zeros((S, A))
                for s, a, av in samples:
                    grad[s, a] += float(wdir @ av)
                    cnt[s, a] += 1
                self.pi.theta += lr * (grad / np.maximum(cnt, 1))

            # decaying entropy regularization (exploration)
            frac = min(1.0, step / (cfg["ent_anneal_frac"] * cfg["total_steps"]))
            beta = cfg["ent_coef"] * (1.0 - frac)
            if beta > 0:
                for s in visited:
                    p = self.pi.probs(s)
                    H = -np.sum(p * np.log(p + 1e-12))
                    self.pi.theta[s] += lr * beta * (-p * (np.log(p + 1e-12) + H))

            while step >= next_eval and next_eval <= cfg["total_steps"]:
                self._record(next_eval, self._evaluate(), rows)
                next_eval += cfg["eval_interval"]

        return rows
