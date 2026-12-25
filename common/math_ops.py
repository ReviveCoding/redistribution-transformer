"""Four-class probability projections, residual fitting and mass transfers."""

from dataclasses import dataclass
import numpy as np
from .data import TRAIN


def sm(x):
    a = np.exp(x - x.max(-1, keepdims=True))
    return a / a.sum(-1, keepdims=True)


def lp(x):
    return np.log(np.maximum(1.0e-30, x))


def center(x):
    return x - x.mean(-1, keepdims=True)


def winner(p):
    """Return a mask with one true entry per row, breaking ties by column order."""
    return np.arange(4) == np.argmax(p, axis=1)[:, None]


def bridge(a, p, win):
    """Minimize KL(a || x) with x_i / x_j bounded by p_i / p_j for winner j."""
    if not (win.sum(axis=1) == 1).all():
        win = winner(win)
    c = p / p.max(-1, keepdims=True)
    top_mass = (a * win).sum(-1, keepdims=True)
    others = a * (~win)
    limits = c * (~win)
    height = top_mass
    for _ in range(3):
        active = others > limits * height
        height = (top_mass + (others * active).sum(-1, keepdims=True)) / (
            1 + (limits * active).sum(-1, keepdims=True)
        )
    return np.where(win, height, np.minimum(a, c * height))


def bound(p, x):
    shift = center(lp(x) - lp(p))
    scale = np.maximum(1.0, np.linalg.norm(shift, axis=1, keepdims=True) / (2.0 * np.log(2.0)))
    return sm(lp(p) + shift / scale)


def basis(x, q, t, z):
    n, d = x.shape
    design = np.empty((n, 3 * d + 29), dtype=np.float64)
    design[:, 0] = 1.0
    raw = design[:, 1 : 1 + d]
    raw[:] = np.asarray(x, dtype=np.float32)
    magnitude = design[:, 1 + d : 1 + 2 * d]
    np.abs(raw, out=magnitude)
    excess = design[:, 1 + 2 * d : 1 + 3 * d]
    np.subtract(magnitude, 1.0, out=excess)
    np.maximum(excess, 0.0, out=excess)
    signal = design[:, 1 + 3 * d :]
    signal[:, :4] = q
    signal[:, 4:8] = t
    signal[:, 8:12] = z
    signal[:, 12:16] = center(lp(t)) * 0.35
    signal[:, 16:20] = center(lp(q)) * 0.35
    signal[:, 20:24] = np.clip(center(lp(z)), -6, 6) * 0.12
    np.subtract(q, t, out=signal[:, 24:28])
    return design


@dataclass(frozen=True)
class Features:
    design: np.ndarray
    z: np.ndarray


def prepare(d):
    z = sm(d["z"])
    return Features(basis(d["x"], d["q"], d["t"], z), z)


def fit(X, t, y, r):
    # The softmax Hessian is bounded above by I/2, so all iterations share one solve.
    design = X[:TRAIN]
    weights = np.zeros((design.shape[1], 4))
    curvature = 0.5 * design.T @ design + TRAIN * r * np.eye(len(weights))
    targets = np.eye(4)[y[:TRAIN]]
    offset = lp(t[:TRAIN])
    solver = np.linalg.solve(curvature, design.T)
    for _ in range(12):
        logits = design @ weights
        weights = solver @ (0.5 * logits + targets - sm(offset + logits))
    return weights


def joint(p, c, win):
    """Project c onto the reference margin intervals by minimizing KL(c || x)."""
    # At scale lam, the winner takes lam*p_j. Each other class is clipped
    # to [lam*p_i/4, lam*p_i]. The row sum determines lam.
    v = np.where(win, 0.0, c)
    lower = np.where(win, p, p * 0.25)
    lam = np.ones_like(p[:, :1])
    for _ in range(4):
        hi = v > p * lam
        lo = v < lower * lam
        slope = np.where(hi, p, np.where(lo, lower, 0.0)).sum(1, keepdims=True)
        fixed = np.where(hi | lo, 0.0, v).sum(1, keepdims=True)
        lam = (1.0 - fixed) / slope
        lam = np.clip(lam, 1.0, 4.0)
    z = np.minimum(p * lam, np.maximum(v, lower * lam))
    unresolved = abs(z.sum(1) - 1.0) > 2.0e-13
    # A change of active bounds can skip a knot. Locate the root between sorted knots.
    if unresolved.any():
        upper = p[unresolved]
        target = v[unresolved]
        floor = lower[unresolved]
        knots = np.sort(
            np.clip(
                np.c_[target / upper, target / floor, np.ones(len(target)), 4 * np.ones(len(target))],
                1.0, 4.0,
            ),
            axis=1,
        )
        mass = np.minimum(
            knots[:, :, None] * upper[:, None, :],
            np.maximum(target[:, None, :], knots[:, :, None] * floor[:, None, :])
        ).sum(2)
        idx = (mass < 1.0).sum(1).clip(1, len(knots[0]) - 1)
        rows = np.arange(len(target))
        midpoint = (knots[rows, idx - 1] + knots[rows, idx])[:, None] * 0.5
        hi = target > upper * midpoint
        lo = target < floor * midpoint
        scale = (1.0 - np.where(hi | lo, 0.0, target).sum(1, keepdims=True)) / np.where(
            hi, upper, np.where(lo, floor, 0.0)
        ).sum(1, keepdims=True)
        z[unresolved] = np.minimum(scale * upper, np.maximum(target, floor * scale))
    if not abs(z.sum(1) - 1.0).max() < 1e-10:
        raise ArithmeticError("projection lost mass")
    return z


def minimax(p, a, b, win):
    """Maximize the smaller expected log gain under a and b."""
    at_a = joint(p, a, win)
    d = b - a

    def derivative(x):
        return -(d * np.log(x / p)).sum(1)

    initial_slope = derivative(at_a)
    active = initial_slope > 1.0e-14
    mix = active.astype(float)[:, None]
    # derivative() returns the negative slope of the convex dual. Only rows
    # with a positive result at a need the projection at b.
    x = at_a.copy()
    interior = np.zeros(len(p), dtype=bool)
    if active.any():
        x[active] = joint(p[active], b[active], win[active])
        interior[active] = -(d[active] * np.log(x[active] / p[active])).sum(1) < -1.0e-14
    if interior.any():
        ref = p[interior]
        direction = d[interior]
        start = a[interior]
        mask = win[interior]
        lo = np.zeros((len(ref), 1))
        hi = lo + 1.0
        left = at_a[interior].copy()
        right = x[interior].copy()
        end = b[interior]
        for _ in range(22):
            t = 0.5 * (lo + hi)
            y = joint(ref, (1.0 - t) * start + t * end, mask)
            pos = ((-np.log(y / ref)) * direction).sum(1, keepdims=True) > 0.0
            left = np.where(pos, y, left)
            right = np.where(pos, right, y)
            lo = np.where(pos, t, lo)
            hi = np.where(pos, hi, t)
        log_left = np.log(left / ref)
        log_right = np.log(right / ref)
        left_slope = (log_left * direction).sum(1, keepdims=True)
        right_slope = (log_right * direction).sum(1, keepdims=True)
        kappa = np.clip(-left_slope / np.maximum(right_slope - left_slope, 1.0e-300), 0.0, 1.0)
        z = ref * np.exp(log_left + kappa * (log_right - log_left))
        mix[interior] = (1.0 - kappa) * lo + kappa * hi
        x[interior] = z / z.sum(1, keepdims=True)
    gain = np.log(x / p)
    gain_a = (a * gain).sum(1, keepdims=True)
    gain_b = (b * gain).sum(1, keepdims=True)
    # Keep the reference unless both expected gains exceed the numerical threshold.
    x = np.where(np.minimum(gain_a, gain_b) > 1.0e-12, x, p)
    return x, mix


def realize(p, t, q, z, x, audit=False):
    """Move from p to x in two steps without re-exporting incoming mass."""
    j = p.argmax(1)
    idx = np.arange(len(p))
    h = x[idx, j, None] / p[idx, j, None]
    alpha = 2.0 / (2.0 + h)
    current = p
    history = []
    if audit:
        mean = t
        second = t * t + 0.25 * ((t - q) ** 2 + (t - z) ** 2)
        retained = p
    for target in [p + (x - p) * alpha, x]:
        sent = np.maximum(current - target, 0.0)
        need = np.maximum(target - current, 0.0)
        incoming = need.sum(1, keepdims=True)
        outgoing = sent.sum(1, keepdims=True)
        share = need / np.maximum(incoming, 1.0e-30)
        updated = current - sent + share * outgoing
        moving = (incoming > 1.0e-15) & (outgoing > 1.0e-15)
        # A vanishing total on either side leaves the row unchanged.
        updated = np.where(moving, updated, current)
        if not audit:
            current = updated
            continue
        sent = np.where(moving, sent, 0.0)
        next_mean, next_second = [
            ((current - sent) * f + share * (f * sent).sum(1, keepdims=True)) / updated
            for f in (mean, second)
        ]
        retained_next = retained * (1.0 - sent / current)
        history.append((
            current, mean, second, retained, updated, next_mean, next_second, retained_next,
            sent[:, :, None] * share[:, None, :],
        ))
        current, mean, second, retained = updated, next_mean, next_second, retained_next
    return (current, history) if audit else current


def margin(p):
    return np.log(p.max(1, keepdims=True) / p)


def box(p, m, c):
    """Project c with lower margins from m and upper margins from p."""
    rows = np.arange(len(p))
    winner_idx = p.argmax(1)
    hi = m * (p[rows, winner_idx] / m[rows, winner_idx])[:, None]
    lo = 0.25 * p
    lo[rows, winner_idx] = hi[rows, winner_idx] = p[rows, winner_idx]
    if not np.min(hi - lo) > -1e-10:
        raise ValueError("infeasible margin interval")
    knots = np.sort(
        np.clip(np.c_[c / hi, c / lo, np.ones(len(rows)), 4 * np.ones(len(rows))], 1.0, 4.0), axis=1
    )
    mass = np.clip(
        c[:, None, :], lo[:, None, :] * knots[:, :, None], hi[:, None, :] * knots[:, :, None]).sum(2
    )
    idx = (mass < 1).sum(1).clip(1, knots.shape[1] - 1)
    midpoint = (knots[rows, idx - 1] + knots[rows, idx])[:, None] / 2
    active = (c > hi * midpoint) | (c < lo * midpoint)
    active[rows, winner_idx] = True
    lam = (1.0 - np.where(active, 0.0, c).sum(1, keepdims=True)) / np.where(
        active, np.where(c > hi * midpoint, hi, lo), 0.0
    ).sum(1, keepdims=True)
    z = np.clip(c, lo * lam, hi * lam)
    if not abs(z.sum(1) - 1.0).max() < 1.0e-10:
        raise ArithmeticError("box projection lost mass")
    return z


def top(p, c, cap=0.0):
    mask = winner(p)
    # Near a tie the required margin cannot exceed the original lead.
    margins = margin(p)
    return bridge(c, np.exp(-np.minimum(max(1e-6, cap), margins)), mask)
