"""v0.1a minimax targets and two-step transfers."""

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
    transported = _transfer(p, t, d["q"][rows], features.z[rows], estimate, w[0])
    return (1.0 - w[1]) * p + w[1] * transported


def candidates(d, features, residual=None):
    # The ridge fits do not depend on the anchor seed.
    for ridge in (0.006, 0.06, 0.6, 1.0e6):
        coefficients = (
            residual
            if ridge == 0.06 and residual is not None
            else fit(features.design, d["t"], d["y"][:TRAIN], ridge)
        )
        yield coefficients, sm(lp(d["t"][VALID]) + features.design[VALID] @ coefficients)


def train(d, k, features=None, *, fits=None):
    if features is None:
        features = prepare(d)
    p = d["anchor"][k, VALID]
    t = d["t"][VALID]
    best = np.inf
    for coefficients, estimate in candidates(d, features) if fits is None else fits:
        for rho in (0.10, 0.80):
            transported = _transfer(p, t, d["q"][VALID], features.z[VALID], estimate, rho)
            score, beta = best_blend(p, transported, d["y"][VALID], offset=True)
            if score < best - TIE:
                best = score
                result = np.r_[rho, beta, coefficients.ravel()]
    return result
