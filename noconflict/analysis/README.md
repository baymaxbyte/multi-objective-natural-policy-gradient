# Analysis: main-results figures & table

Turns per-seed training logs into the three deliverables:

1. **`learning_curves.png`** — one panel per objective, `J_i` vs environment
   steps, mean ± 95% CI over seeds, one line per method.
2. **`objective_space.png`** (2-objective tasks only) — each method traces
   `(J₁, J₂)` over checkpoints; dashed reference Pareto front from a
   linear-scalarization sweep.
3. **`final_criteria.png`** + **`final_criteria.csv`** — final
   `Σᵢ Jᵢ`, `minᵢ Jᵢ`, `Σᵢ log Jᵢ` on **normalized** returns, per method,
   mean ± 95% CI.

## Results schema (the only contract)

Long/tidy CSV, one row per objective per checkpoint per seed:

| column | type | meaning |
|---|---|---|
| `env` | str | environment id, e.g. `deep-sea-treasure-v0` |
| `method` | str | algorithm name (becomes a legend entry) |
| `seed` | int | run seed |
| `step` | int | environment steps at this checkpoint |
| `objective` | str | objective name/index, e.g. `J1` |
| `J` | float | evaluated return of that objective (higher = better) |

Optional **Pareto-front** CSV (wide): `env, J1, J2` — one row per front point.

## Try it now (synthetic data)

```bash
pip install -r requirements.txt
python3 scripts/demo.py          # writes results/synthetic/ and figures/synthetic/
```

## Run on real logs

```bash
python3 scripts/make_figures.py --runs results/runs.csv \
    --front results/pareto_front.csv --outdir figures/
```

## Conventions & choices (easy to change)

- **Maximize every objective.** Store a time penalty as a negative number so
  "improving" is always "up".
- **95% CI = t-distribution** across seeds (`--ci t|normal|bootstrap`).
- **Normalization** for the criteria: per-objective min–max over the pooled
  final per-seed returns ∪ the reference front → `[0, 1]`. For `Σ log Jᵢ` the
  value is remapped to `[ε, 1]` (`--eps`, default `1e-3`) so the log is finite.
- **Final** = the last checkpoint per seed, or the last `≤ --at-step`.
