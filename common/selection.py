"""Same validation-only criterion, candidate order and tie tolerance for all heads."""

import numpy as np
from .data import TRAIN

BLENDS = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)
TIE = 1.0e-12
ROWS = np.arange(TRAIN)


def risk(loss, baseline):
    if loss.ndim not in (1, 2) or loss.shape[-1] != TRAIN or baseline.shape != (TRAIN,):
        raise ValueError("expected 300 paired validation losses")
    return loss.mean(axis=-1) + 0.4 * (loss - baseline).std(axis=-1, ddof=1) / np.sqrt(TRAIN)


def best_blend(p, t, y, *, offset=False):
    # Score only the true-class column of the validation set.
    a = p[ROWS, y]
    b = t[ROWS, y]

    def log(x):
        return -np.log(np.maximum(1.0e-30, x) if offset else x)

    base = log(a)
    best = np.inf
    for beta in BLENDS:
        v = risk(log(a + beta * (b - a) if offset else (1 - beta) * a + beta * b), base)
        if v < best - TIE:
            best = v
            choice = beta
    return best, choice
