"""Free, winner-preserving and margin-preserving projections of one expert mixture."""

from common.data import VALID, TEST
from common.math_ops import joint, top, winner
from common.selection import best_blend
from common.experts import experts as experts

MODES = ("winner", "free", "strict")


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
