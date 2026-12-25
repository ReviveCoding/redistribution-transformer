"""Paired validation risk and blend selection in grid order."""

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
    # The two interpolation formulas preserve the rounding of the original fits.
    reference = p[ROWS, y]
    proposal = t[ROWS, y]

    def log(x):
        return -np.log(np.maximum(1.0e-30, x) if offset else x)

    base = log(reference)
    best = np.inf
    for beta in BLENDS:
        prob = (
            reference + beta * (proposal - reference)
            if offset
            else (1 - beta) * reference + beta * proposal
        )
        score = risk(log(prob), base)
        if score < best - TIE:
            best = score
            choice = beta
    return best, choice
