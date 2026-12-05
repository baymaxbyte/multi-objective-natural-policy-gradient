"""MO-Gymnasium env helpers: construction and discrete-state encoding."""
from __future__ import annotations

import numpy as np
import mo_gymnasium as mo


def make_env(env_id: str = "deep-sea-treasure-v0"):
    return mo.make(env_id)


def n_objectives(env) -> int:
    return int(env.unwrapped.reward_space.shape[0])


class DiscreteEncoder:
    """Map an integer Box observation vector to a flat state index.

    Works for envs whose observation is a small integer vector (e.g. the
    (row, col) position in deep-sea-treasure).
    """

    def __init__(self, observation_space):
        self.low = np.asarray(observation_space.low).astype(int)
        high = np.asarray(observation_space.high).astype(int)
        self.sizes = (high - self.low + 1).astype(int)
        self.n_states = int(np.prod(self.sizes))

    def index(self, obs) -> int:
        o = np.asarray(obs).astype(int) - self.low
        o = np.clip(o, 0, self.sizes - 1)
        idx = 0
        for v, s in zip(o, self.sizes):
            idx = idx * int(s) + int(v)
        return idx
