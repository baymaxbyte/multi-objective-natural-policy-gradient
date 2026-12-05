"""Weight rules for multi-objective natural policy gradient (paper Sec. III-VI).

Unified update:  theta <- theta + eta * F^{-1} G w*.

For a tabular softmax policy the natural gradient F^{-1} g_i equals the
per-objective advantage A_i, so the update direction is  sum_i w*_i A_i(s, a).
The m x m interaction matrix K = G^T F^{-1} G is then estimated on-policy as

    K_ij = E_{s~d, a~pi}[ A_i(s, a) * A_j(s, a) ]           (a PSD Gram matrix)

and each method solves a small m-variable convex program on K for w*:

    Sum     : argmin_{w >= 1}        1/2 w^T K w                     (Eq. 9)
    Max-min : argmin_{w in simplex}  1/2 w^T K w                     (Eq. 16)
    Nash    : argmin_{w > 0}         1/2 w^T K w - sum_i log w_i     (Eq. 24)

`Fixed` is plain linear scalarization (w = lambda), used to build the reference
Pareto front from a weight sweep.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def _psd(K, damp):
    K = 0.5 * (K + K.T)
    return K + damp * np.eye(K.shape[0])


class WeightRule:
    name = "base"

    def weights(self, K: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Sum(WeightRule):
    """Maximize total improvement without conflict:  min_{w>=1} 1/2 w^T K w."""
    name = "Sum"

    def __init__(self, damp: float = 1e-6):
        self.damp = damp

    def weights(self, K):
        K = _psd(K, self.damp)
        m = K.shape[0]
        r = minimize(lambda w: 0.5 * w @ K @ w, np.ones(m),
                     jac=lambda w: K @ w, bounds=[(1.0, None)] * m,
                     method="L-BFGS-B")
        return r.x


class MaxMin(WeightRule):
    """Maximize worst-case improvement:  min_{w in simplex} 1/2 w^T K w."""
    name = "Max-min"

    def __init__(self, damp: float = 1e-6):
        self.damp = damp

    def weights(self, K):
        K = _psd(K, self.damp)
        m = K.shape[0]
        cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0,
                 "jac": lambda w: np.ones(m)},)
        r = minimize(lambda w: 0.5 * w @ K @ w, np.full(m, 1.0 / m),
                     jac=lambda w: K @ w, bounds=[(0.0, None)] * m,
                     constraints=cons, method="SLSQP")
        w = np.clip(r.x, 0.0, None)
        s = w.sum()
        return w / s if s > 0 else np.full(m, 1.0 / m)


class Nash(WeightRule):
    """Nash bargaining:  min_{w>0} 1/2 w^T K w - sum_i log w_i."""
    name = "Nash"

    def __init__(self, damp: float = 1e-6):
        self.damp = damp

    def weights(self, K):
        K = _psd(K, self.damp)
        m = K.shape[0]
        r = minimize(lambda w: 0.5 * w @ K @ w - np.log(w).sum(), np.ones(m),
                     jac=lambda w: K @ w - 1.0 / w, bounds=[(1e-8, None)] * m,
                     method="L-BFGS-B")
        return r.x


class Fixed(WeightRule):
    """Plain linear scalarization with a fixed weight vector (for the sweep)."""
    name = "Fixed"

    def __init__(self, weight):
        self.w = np.asarray(weight, dtype=float)

    def weights(self, K):
        return self.w
