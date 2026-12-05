# multi-objective-natural-policy-gradient

Multi-objective reinforcement learning using natural policy gradient methods.

Three multi-objective NPG weight rules share the update
`θ ← θ + η F⁻¹G w*`, with `w*` from a small program on `K = GᵀF⁻¹G`:

- **Sum** — `argmin_{w≥1} ½wᵀKw` (maximize total improvement without conflict)
- **Max-min** — `argmin_{w∈Δ} ½wᵀKw` (maximize worst-case improvement; MGDA analogue)
- **Nash** — `argmin_{w>0} ½wᵀKw − Σ log wᵢ` (Nash bargaining)

## Repository layout

- `training/` — tabular MO-NPG trainer for MO-Gymnasium envs
  - `scalarization.py` — the three weight rules (+ `Fixed` for the linear sweep)
  - `trainer.py`, `policy.py`, `envs.py` — NPG loop, softmax policy, env/state encoding
- `analysis/` — per-seed logs → the result figures/table (`results.py`, `metrics.py`,
  `figures.py`); see `analysis/README.md` for the log schema
- `scripts/` — `run_experiments.py` (train the 3 methods + linear-scalarization sweep),
  `make_figures.py`, `demo.py` (synthetic smoke test)
- `results/` — run logs (`runs.csv`) and reference fronts (`pareto_front.csv`)
- `figures/` — generated figures and `final_criteria.csv`

## Reproduce

```bash
pip install -r requirements.txt
# train Sum / Max-min / Nash (10 seeds) + the linear-scalarization sweep
python3 scripts/run_experiments.py --mode all --seeds 10 --total-steps 150000 \
    --sweep-weights 9 --sweep-seeds 5 --outdir results/dst
# build the three deliverables
python3 scripts/make_figures.py --runs results/dst/runs.csv \
    --front results/dst/pareto_front.csv --outdir figures/dst
```

Results shown in `figures/dst/` are from `deep-sea-treasure-v0` (2 objectives,
10 seeds). The `figures/synthetic/` set is an illustrative pipeline demo
(`scripts/demo.py`) with placeholder methods, not a result.

## Citing

This project builds on [MO-Gymnasium](https://mo-gymnasium.farama.org/). If you use MO-Gymnasium in your research, please cite:

```bibtex
@inproceedings{felten_toolkit_2023,
	author = {Felten, Florian and Alegre, Lucas N. and Now{\'e}, Ann and Bazzan, Ana L. C. and Talbi, El Ghazali and Danoy, Gr{\'e}goire and Silva, Bruno C. {\relax da}},
	title = {A Toolkit for Reliable Benchmarking and Research in Multi-Objective Reinforcement Learning},
	booktitle = {Proceedings of the 37th Conference on Neural Information Processing Systems ({NeurIPS} 2023)},
	year = {2023}
}
```
