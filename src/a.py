"""v0.1a. Minimax target and two transport steps."""

import numpy as np
from common.data import TRAIN, VALID
from common.math_ops import sm, lp, prepare, minimax, realize, fit, winner
from common.selection import best_blend, TIE


def _transfer(p, t, q, z, estimate, rho):
    target, _ = minimax(p, estimate, (1.0 - rho) * estimate + rho * t, winner(p))
    return realize(p, t, q, z, target)


def predict(d, k, w, features=None, rows=slice(None)):
    p = d["anchor"][k, rows]
    if w[1] == 0.0:
        return p.copy()
    if features is None:
        features = prepare(d)
    t = d["t"][rows]
    estimate = sm(lp(t) + features.design[rows] @ w[2:].reshape(-1, 4))
    last = _transfer(p, t, d["q"][rows], features.z[rows], estimate, w[0])
    return (1.0 - w[1]) * p + w[1] * last


def candidates(d, features, residual=None):
    # All posterior seeds use the same validation design and ridge coefficients.
    for ridge in (0.006, 0.06, 0.6, 1.0e6):
        w = (
            residual
            if ridge == 0.06 and residual is not None
            else fit(features.design, d["t"], d["y"][:TRAIN], ridge)
        )
        yield w, sm(lp(d["t"][VALID]) + features.design[VALID] @ w)


def train(d, k, features=None, *, fits=None):
    if features is None:
        features = prepare(d)
    p = d["anchor"][k, VALID]
    t = d["t"][VALID]
    best = np.inf
    for w, estimate in candidates(d, features) if fits is None else fits:
        for rho in (0.10, 0.80):
            z = _transfer(p, t, d["q"][VALID], features.z[VALID], estimate, rho)
            v, beta = best_blend(p, z, d["y"][VALID], offset=True)
            if v < best - TIE:
                best = v
                result = np.r_[rho, beta, w.ravel()]
    return result
