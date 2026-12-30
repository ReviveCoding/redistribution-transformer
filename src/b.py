"""Free, winner-preserving and margin-preserving projections of one expert mixture."""

import numpy as np

from common.data import VALID, TEST
from common.math_ops import joint, top, winner
from common.selection import best_blend
from common.experts import CHANNELS, experts as experts
from common.models import load_pack

MODES = ("winner", "free", "strict")
TIE_WINDOW = 8 * np.finfo(np.float64).eps


def replay_free(channels, weights, stem):
    """Resolve ambiguous b_free rows without changing the fit or the other heads."""
    free = channels["mix"][TEST]
    tied = (free.max(axis=1, keepdims=True) - free <= TIE_WINDOW).sum(axis=1) > 1
    if not tied.any():
        return free

    # SLSQP can leave different sub-ulp residues at the uniform vertex. Only
    # there, use the original training run's weights to order an effective tie.
    # No labels or saved predictions enter the calculation.
    if weights[:-1].sum() <= TIE_WINDOW and abs(weights[-1] - 1.0) <= TIE_WINDOW:
        saved = load_pack(stem, full=True)["mix"]
        if not (
            saved.shape == weights.shape
            and (saved >= 0).all()
            and saved[:-1].sum() <= TIE_WINDOW
            and abs(saved[-1] - 1.0) <= TIE_WINDOW
            and np.max(np.abs(weights - saved)) <= TIE_WINDOW
        ):
            raise ArithmeticError(f"{stem}: inconsistent uniform mixture")
        weights = saved

    # Match the fixed native reduction only on tied rows.
    terms = [channels[k][TEST][tied] * w for k, w in zip(CHANNELS, weights, strict=True)]
    a, b, c, d, e, f = terms
    resolved = ((a + c) + (b + d)) + (e + f)
    if not np.all(np.abs(resolved - free[tied]) <= TIE_WINDOW):
        raise ArithmeticError(f"{stem}: excessive tie adjustment")
    result = free.copy()
    result[tied] = resolved
    return result


def strict(p, free, beta):
    if beta == 0.0:
        return p.copy()
    target = joint(p, free, winner(p))
    return (1.0 - beta) * p + beta * target


def select(p, free, y):
    target = joint(p, free, winner(p))
    return best_blend(p, target, y)[1]


def predict(p, h, y, modes=MODES, *, evaluation_only=False, keep_strict=False):
    rows = TEST if evaluation_only else slice(None)
    free = h["mix"]
    out = {}
    if "winner" in modes:
        out["winner"] = top(p[rows], free[rows])
    if "free" in modes:
        out["free"] = free[rows]
    if "strict" in modes:
        beta = select(p[VALID], free[VALID], y[VALID])
        strict_rows = slice(None) if keep_strict else rows
        out["strict"] = strict(p[strict_rows], free[strict_rows], beta)
    return out
