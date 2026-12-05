"""Tabular softmax policy.

For a tabular softmax policy the natural policy gradient has a clean form: the
natural-gradient step for ``theta[s, a]`` is just the (scalarized) advantage
``A(s, a)``, independent of the current action probabilities. The trainer
therefore updates ``theta`` directly by the advantage signal.
"""
from __future__ import annotations

import numpy as np


class TabularSoftmaxPolicy:
    def __init__(self, n_states: int, n_actions: int, rng: np.random.Generator):
        self.theta = np.zeros((n_states, n_actions), dtype=float)
        self.rng = rng

    def probs(self, s: int) -> np.ndarray:
        z = self.theta[s]
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def sample(self, s: int) -> int:
        p = self.probs(s)
        return int(np.searchsorted(np.cumsum(p), self.rng.random()))

    def greedy(self, s: int) -> int:
        return int(np.argmax(self.theta[s]))
