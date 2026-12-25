"""Shared four-class geometry, feature map and transport machinery."""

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
    """First maximum, identical to NumPy argmax and C++ max_element."""
    return np.arange(4) == np.argmax(p, axis=1)[:, None]


def bridge(a, p, win):
    # Minimum relative entropy D(a||x) subject to x_i<=c_i*x_j.
    if not (win.sum(axis=1) == 1).all():
        win = winner(win)
    c = p / p.max(-1, keepdims=True)
    j = (a * win).sum(-1, keepdims=True)
    A = a * (~win)
    C = c * (~win)
    h = j
    for _ in range(3):
        m = A > C * h
        h = (j + (A * m).sum(-1, keepdims=True)) / (1 + (C * m).sum(-1, keepdims=True))
    return np.where(win, h, np.minimum(a, c * h))


def bound(p, x):
    d = center(lp(x) - lp(p))
    g = np.maximum(1.0, np.linalg.norm(d, axis=1, keepdims=True) / (2.0 * np.log(2.0)))
    return sm(lp(p) + d / g)


def basis(x, q, t, z):
    n, d = x.shape
    design = np.empty((n, 3 * d + 29), dtype=np.float64)
    design[:, 0] = 1.0
    X = design[:, 1 : 1 + d]
    X[:] = np.asarray(x, dtype=np.float32)
    magnitude = design[:, 1 + d : 1 + 2 * d]
    np.abs(X, out=magnitude)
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
    # Bounded multiclass Hessian: diag(p)-pp' <= I/2.
    A = X[:TRAIN]
    W = np.zeros((A.shape[1], 4))
    H = 0.5 * A.T @ A + TRAIN * r * np.eye(len(W))
    Y = np.eye(4)[y[:TRAIN]]
    o = lp(t[:TRAIN])
    D = np.linalg.solve(H, A.T)
    for _ in range(12):
        logits = A @ W
        W = D @ (0.5 * logits + Y - sm(o + logits))
    return W


def joint(p, c, win):
    # Exact finite breakpoints for sum_i clip(c_i,lambda*p_i/4,lambda*p_i) with winner fixed at lambda*p_j.
    # Safeguard by evaluating all breakpoints if a fixed-active-set pass crosses a kink.
    v = np.where(win, 0.0, c)
    lower = np.where(win, p, p * 0.25)
    lam = np.ones_like(p[:, :1])
    for _ in range(4):
        hi = v > p * lam
        lo = v < lower * lam
        slope = np.where(hi, p, np.where(lo, lower, 0.0)).sum(1, keepdims=True)
        cons = np.where(hi | lo, 0.0, v).sum(1, keepdims=True)
        lam = (1.0 - cons) / slope
        lam = np.clip(lam, 1.0, 4.0)
    z = np.minimum(p * lam, np.maximum(v, lower * lam))
    bad = abs(z.sum(1) - 1.0) > 2.0e-13
    if bad.any():
        P = p[bad]
        A = v[bad]
        L = lower[bad]
        b = np.sort(
            np.clip(np.c_[A / P, A / L, np.ones(len(A)), 4 * np.ones(len(A))], 1.0, 4.0), axis=1
        )
        y = np.minimum(
            b[:, :, None] * P[:, None, :], np.maximum(A[:, None, :], b[:, :, None] * L[:, None, :])
        ).sum(2)
        i = (y < 1.0).sum(1).clip(1, len(b[0]) - 1)
        I = np.arange(len(A))
        a = (b[I, i - 1] + b[I, i])[:, None] * 0.5
        hi = A > P * a
        lo = A < L * a
        h = (1.0 - np.where(hi | lo, 0.0, A).sum(1, keepdims=True)) / np.where(
            hi, P, np.where(lo, L, 0.0)
        ).sum(1, keepdims=True)
        z[bad] = np.minimum(h * P, np.maximum(A, L * h))
    if not abs(z.sum(1) - 1.0).max() < 1e-10:
        raise ArithmeticError("projection lost mass")
    return z


def minimax(p, a, b, win):
    # Maximize the minimum cross-entropy difference over the convex hull of a,b.
    u = joint(p, a, win)
    d = b - a

    def derivative(x):
        return -(d * np.log(x / p)).sum(1)

    upper = derivative(u)
    active = upper > 1.0e-14
    mix = active.astype(float)[:, None]
    # Convexity rules out the other endpoint whenever the derivative
    # at the first endpoint is already nonpositive.
    x = u.copy()
    mid = np.zeros(len(p), dtype=bool)
    if active.any():
        x[active] = joint(p[active], b[active], win[active])
        mid[active] = -(d[active] * np.log(x[active] / p[active])).sum(1) < -1.0e-14
    if mid.any():
        P = p[mid]
        D = d[mid]
        A = a[mid]
        W = win[mid]
        lo = np.zeros((len(P), 1))
        hi = lo + 1.0
        left = u[mid].copy()
        right = x[mid].copy()
        B = b[mid]
        for _ in range(22):
            t = 0.5 * (lo + hi)
            y = joint(P, (1.0 - t) * A + t * B, W)
            pos = ((-np.log(y / P)) * D).sum(1, keepdims=True) > 0.0
            left = np.where(pos, y, left)
            right = np.where(pos, right, y)
            lo = np.where(pos, t, lo)
            hi = np.where(pos, hi, t)
        rl = np.log(left / P)
        rr = np.log(right / P)
        gl = (rl * D).sum(1, keepdims=True)
        gr = (rr * D).sum(1, keepdims=True)
        kappa = np.clip(-gl / np.maximum(gr - gl, 1.0e-300), 0.0, 1.0)
        z = P * np.exp(rl + kappa * (rr - rl))
        mix[mid] = (1.0 - kappa) * lo + kappa * hi
        x[mid] = z / z.sum(1, keepdims=True)
    gain = np.log(x / p)
    ga = (a * gain).sum(1, keepdims=True)
    gb = (b * gain).sum(1, keepdims=True)
    # Safeguard finite bisection error by keeping p in non-positive cases.
    x = np.where(np.minimum(ga, gb) > 1.0e-12, x, p)
    return x, mix


def realize(p, t, q, z, x, audit=False):
    # Exact two-step construction with no re-export. Intermediate odds remain within factor two.
    j = p.argmax(1)
    idx = np.arange(len(p))
    h = x[idx, j, None] / p[idx, j, None]
    alpha = 2.0 / (2.0 + h)
    m = p
    hist = []
    if audit:
        u = t
        v = t * t + 0.25 * ((t - q) ** 2 + (t - z) ** 2)
        ret = p
    for g in [p + (x - p) * alpha, x]:
        sent = np.maximum(m - g, 0.0)
        need = np.maximum(g - m, 0.0)
        incoming = need.sum(1, keepdims=True)
        outgoing = sent.sum(1, keepdims=True)
        frac = need / np.maximum(incoming, 1.0e-30)
        N = m - sent + frac * outgoing
        ok = (incoming > 1.0e-15) & (outgoing > 1.0e-15)
        # Exact zero movements or roundoff-sized discrepancies are left unchanged.
        N = np.where(ok, N, m)
        if not audit:
            m = N
            continue
        sent = np.where(ok, sent, 0.0)
        U, V = [((m - sent) * f + frac * (f * sent).sum(1, keepdims=True)) / N for f in (u, v)]
        K = ret * (1.0 - sent / m)
        hist.append((m, u, v, ret, N, U, V, K, sent[:, :, None] * frac[:, None, :]))
        m, u, v, ret = N, U, V, K
    return (m, hist) if audit else m


def margin(p):
    return np.log(p.max(1, keepdims=True) / p)


def box(p, m, c):
    # Exact KL projection via the breakpoint interval of row-wise clipped affine sums.
    I = np.arange(len(p))
    j = p.argmax(1)
    hi = m * (p[I, j] / m[I, j])[:, None]
    lo = 0.25 * p
    lo[I, j] = hi[I, j] = p[I, j]
    if not np.min(hi - lo) > -1e-10:
        raise ValueError("infeasible margin interval")
    b = np.sort(np.clip(np.c_[c / hi, c / lo, np.ones(len(I)), 4 * np.ones(len(I))], 1.0, 4.0), axis=1)
    y = np.clip(c[:, None, :], lo[:, None, :] * b[:, :, None], hi[:, None, :] * b[:, :, None]).sum(2)
    k = (y < 1).sum(1).clip(1, b.shape[1] - 1)
    a = (b[I, k - 1] + b[I, k])[:, None] / 2
    active = (c > hi * a) | (c < lo * a)
    active[I, j] = True
    lam = (1.0 - np.where(active, 0.0, c).sum(1, keepdims=True)) / np.where(
        active, np.where(c > hi * a, hi, lo), 0.0
    ).sum(1, keepdims=True)
    z = np.clip(c, lo * lam, hi * lam)
    if not abs(z.sum(1) - 1.0).max() < 1.0e-10:
        raise ArithmeticError("box projection lost mass")
    return z


def top(p, c, cap=0.0):
    w = winner(p)
    # Preserve margins up to cap and a strict incumbent. Original tiny margins kept as is.
    m = margin(p)
    return bridge(c, np.exp(-np.minimum(max(1e-6, cap), m)), w)
