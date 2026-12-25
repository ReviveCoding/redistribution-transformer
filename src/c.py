"""v0.1c. Both envelopes use the same admissible cuts and selection grid."""

import itertools
import numpy as np
from common.data import TRAIN, VALID, TEST
from common.selection import risk, TIE, ROWS
from common.accelerator import pair_scores
from common.experts import CHANNELS as CHANNELS
from common.math_ops import sm, top, bound, box, margin

M = ((np.arange(1, 15)[:, None] >> np.arange(4)) & 1).astype(float)
D = (0.25, 0.5, 0.75)
T = (0.0, 0.002)
P = (1, 3)
CAPS = (0.125, 0.25, 0.5)
RATES = (2.0, 8.0)
B = (0.0, 0.25, 0.5, 1.0)


def norm(v):
    return v / np.maximum(v.sum(1, keepdims=True), 1e-200)


def ordered(d, e):
    """Monotone overlap. For 2 by 2 choose the small side when subtracting fractions."""
    a = norm(d)
    b = norm(e)
    F = a[:, :, None] * b[:, None, :]
    mat = ((a > 0).sum(1) == 2) & ((b > 0).sum(1) == 2)
    if mat.any():
        rows = np.flatnonzero(mat)
        u, v = np.where(a[rows] > 0)[1].reshape(-1, 2).T
        w, z = np.where(b[rows] > 0)[1].reshape(-1, 2).T
        l = a[rows, u]
        r = a[rows, v]
        j = b[rows, w]
        k = b[rows, z]
        diff = np.where(l + j <= r + k, l - j, k - r)
        F[rows, u, w] = np.minimum(l, j)
        F[rows, v, z] = np.minimum(r, k)
        F[rows, u, z] = np.maximum(0.0, diff)
        F[rows, v, w] = np.maximum(0.0, -diff)
    return F


FAMILY = ("pair", "marginal", "static")


def normalize(x):
    return x / np.maximum(1e-100, x.sum(1, keepdims=True))


def pooled(E, w):
    return np.einsum("nec,ne->nc", E, w)


def proposal(p, c, cap, power, mask, eta, limit=None):
    u = p @ M.T
    v = c @ M.T
    if limit is not None:
        v = np.maximum(v, limit @ M.T)
    U = np.where(mask, u, 0.5)
    V = np.where(mask, v, 0.5)
    d = np.clip((U - V) / (U * (1.0 - V).clip(1.0e-30)), 0.0, cap)
    g = -np.log1p(-d * U) + np.log1p(-d) * V
    h = (np.maximum(g, 0.0) ** power) * mask
    z = h / (h.sum(1, keepdims=True) + eta**power)
    w = z / (1.0 - d * U)
    out = p * (1.0 + (w * d * U).sum(1, keepdims=True) - (w * d) @ M)
    return out


def evidence(p, E):
    ratio = (E - p[:, None, :]) / (E + p[:, None, :])
    return (-ratio).clip(0), ratio.clip(0)


def kick(p, c, cap, power, beta, risk, E, *, compare=True, cache=None):
    if cache is None:
        mask = M[:, p.argmax(1)].T == 0.0
        proposal1 = proposal(p, c, cap, power, mask, risk)
        minus, plus = evidence(p, E)
    else:
        mask, proposal1, minus, plus = cache
    x = (1.0 - beta) * p + beta * proposal1
    # Each unit tracks the expert-specific evidence for removing mass at its source and adding it at its destination.
    send = (p - x).clip(0)
    need = (x - p).clip(0)
    size = np.minimum(send.sum(1), need.sum(1))
    a = normalize(send)
    b = normalize(need)
    # Unsigned evidence is bounded by 1 per expert. Ignore mere rounding motions.
    coeff = (size / (size + 0.005))[:, None]
    F = ordered(a, b)
    coupling = F * size[:, None, None]
    # Check the first transfer against the target including rounding error.
    x_exec = p - coupling.sum(2) + coupling.sum(1)
    if not np.max(abs(x_exec - x)) < 1e-9:
        raise ArithmeticError("coupling mismatch")
    pair = (minus * ((F @ plus.transpose(0, 2, 1)).transpose(0, 2, 1))).sum(2) * coeff

    eligible = mask & ((need > 0.0).astype(float) @ M.T == 0.0)
    if not compare:
        return x, eligible, {"pair": pair}
    # Same first and second node information. Replacing the coupling with its independent product factorizes the message.
    sep = (minus * a[:, None]).sum(2) * (plus * b[:, None]).sum(2) * coeff

    # One scalar correction for a 2 x 2 disjoint coupling (all other support patterns have unique coupling).
    def signed(a):
        i = np.argmax(a > 0.0, 1)
        j = 3 - np.argmax(a[:, ::-1] > 0.0, 1)
        return np.eye(4)[i] - np.eye(4)[j], a[np.arange(len(a)), i, None]

    l, r = signed(a)
    u, v = signed(b)
    rho = np.minimum(r, v) - r * v
    delta = ((a > 0).sum(1) == 2) & ((b > 0).sum(1) == 2)
    compact = sep + coeff * delta[:, None] * rho * (minus * l[:, None]).sum(2) * (
        plus * u[:, None]
    ).sum(2)
    if not abs(compact - pair).max() < 1e-8:
        raise ArithmeticError("pair message mismatch")
    msg = {
        "pair": pair,
        "marginal": sep,
        "direct": compact,
        "static": np.zeros_like(sep),
        "static2": np.zeros_like(sep),
    }
    return x, eligible, msg


def finish(p, c, E, w, shared, cap, power, beta, eta, mode, reverse=False):
    if beta == 0.0:
        return p
    x, eligible, msg = shared
    r = normalize(w * np.exp(((-1.0 if reverse else 1.0) * eta) * msg[mode]))
    h = pooled(E, r)
    # Reprice every next cut using the larger donor probability across c and h.
    # Thus neither c nor h can expect a loss in this second step.
    y = (1.0 - beta) * x + beta * proposal(
        x, h, cap, power, eligible, 0.003 if mode == "static2" else 0.001, c
    )
    return y


def weights(w, n):
    five = np.r_[np.ones(5) * 0.2, 0.0]
    return [np.broadcast_to(a, (n, 6)) for a in [five, 0.5 * (five + w)]]


def _grid(p, E, w, *, compare=False, chosen=None, unique=True):
    # Same candidate order as the full grid. All beta=0 entries are identical.
    mask = M[:, p.argmax(1)].T == 0.0
    minus, plus = evidence(p, E)
    for a, u in enumerate(weights(w, len(p))):
        c = pooled(E, u)
        for cap, power in itertools.product(CAPS, P):
            if chosen is not None and tuple(chosen[:3]) != (a, cap, power):
                continue
            first = proposal(p, c, cap, power, mask, 0.001)
            for beta in B:
                base = (a, cap, power, beta)
                if chosen is not None and tuple(chosen[:4]) != base:
                    continue
                if unique and chosen is None and beta == 0 and base != (0, 0.125, 1, 0.0):
                    continue
                sh = kick(
                    p, c, cap, power, beta, 0.001, E, compare=compare, cache=(mask, first, minus, plus)
                )
                for eta in RATES:
                    key = base + (eta,)
                    if chosen is not None and key != tuple(chosen):
                        continue
                    if unique and chosen is None and not beta and eta != 2.0:
                        continue
                    yield key, u, c, sh


def limit(z, ceiling):
    return z if ceiling is None else sm(-np.minimum(margin(z), ceiling))


def select2(p, E, w, y, *, family=FAMILY, ceiling=None):
    if len(p) != TRAIN or len(y) != TRAIN:
        raise ValueError("invalid validation split")
    h = -np.log(p[ROWS, y])
    best = dict.fromkeys(family, np.inf)
    args = {}
    for key, u, c, sh in _grid(p, E, w, compare=tuple(family) != ("pair",)):
        a, cap, power, beta, eta = key
        for mode in family:
            kind = "static2" if mode == "static" and eta == 8.0 else mode
            z = limit(finish(p, c, E, u, sh, cap, power, beta, eta, kind), ceiling)
            val = risk(-np.log(z[ROWS, y]), h)
            if val < best[mode] - TIE:
                best[mode] = val
                args[mode] = key
    return args


PROFILES = tuple(itertools.product(range(2), CAPS, P))
PAIR_KEYS = ((0, CAPS[0], P[0], 0.0, RATES[0]),) + tuple(
    (*profile, beta, eta) for profile in PROFILES for beta in B[1:] for eta in RATES
)


def native_probabilities(p, E, w, y, ceiling):
    priors = weights(w, 1)
    table = np.array([(*priors[i][0], cap, power) for i, cap, power in PROFILES])
    return pair_scores(p, E, table, B[1:], RATES, y, ceiling)


def select_pair(p, E, w, y, ceiling=None):
    q = native_probabilities(p, E, w, y, ceiling)
    if q is not None:
        base = -np.log(p[ROWS, y])
        scores = risk(-np.log(q), base)
        # Keep the ordered tolerance rule instead of changing it to argmin.
        # Resolve a close, non-identical contest with the reference operations.
        dist = np.abs(scores - scores.min())
        if not np.any((dist > 0.0) & (dist <= 4 * TIE)):
            best = 0
            for i, v in enumerate(scores):
                if v < scores[best] - TIE:
                    best = i
            return PAIR_KEYS[best]
    return select2(p, E, w, y, family=("pair",), ceiling=ceiling)["pair"]


def _check_steps(p, x, y, c):
    q = np.arange(len(p))
    j = p.argmax(1)
    step = debit = 0.0
    for m, n in [(p, x), (x, y)]:
        ell = np.log(n / m)
        gap = ell[q, j, None] - ell
        step = max(step, gap.max())
        debit = max(debit, (1.0 - n / m).max())
        if not (gap.min() > -1.0e-9 and step <= np.log(2.0) + 1e-9 and debit <= 0.5 + 1.0e-9):
            raise ArithmeticError("invalid transport step")
        if not abs(n.sum(1) - 1.0).max() < 1e-10:
            raise ArithmeticError("transport lost mass")
    gain = (np.log(y / p) * c).sum(1)
    again = np.minimum((x - p).clip(0.0), (x - y).clip(0.0)).max()
    if not (again < 1e-10 and gain.min() >= -1.0e-9):
        raise ArithmeticError("re-export or negative expected gain")
    return step, debit, again, gain.min()


def apply(p, E, w, theta, ceiling=None):
    """The selected pair only. Auditing extra controls is available in final2."""
    a, cap, power, beta, eta = theta
    if beta == 0.0:
        return limit(p.copy(), ceiling)
    u = weights(w, len(p))[int(a)]
    c = pooled(E, u)
    sh = kick(p, c, cap, int(power), beta, 0.001, E, compare=False)
    z = finish(p, c, E, u, sh, cap, int(power), beta, eta, "pair")
    _check_steps(p, sh[0], z, c)
    return limit(z, ceiling)


def final2(p, E, w, args):
    out = {}
    diags = {}
    for mode, params in args.items():
        a, cap, power, beta, eta = params
        u = weights(w, len(p))[a]
        c = pooled(E, u)
        sh = kick(p, c, cap, power, beta, 0.001, E)
        x, eligible, msg = sh
        modes = [(mode, "static2" if mode == "static" and eta == 8.0 else mode)]
        if mode == "pair":
            modes.extend(
                [
                    ("direct", "direct"),
                    ("fixed", "marginal"),
                    ("no_feedback", "static"),
                    ("reverse", "pair"),
                ]
            )
        for tag, typ in modes:
            y = finish(p, c, E, u, sh, cap, power, beta, eta, typ, tag == "reverse")
            out[tag] = y
            step, debit, again, gain = _check_steps(p, x, y, c)
            if tag == "pair":
                diags = dict(
                    step=step,
                    debit=debit,
                    reexport=again,
                    min_gain=gain,
                    msg_error=abs(msg["pair"] - msg["direct"]).max(),
                    message_changed=int((abs(msg["pair"] - msg["marginal"]).max(1) > 1.0e-10).sum()),
                    active1=int((abs(x - p).max(1) > 1e-10).sum()),
                    active2=int((abs(y - x).max(1) > 1e-10).sum()),
                    norm=np.linalg.norm(
                        np.log(y / p) - np.log(y / p).mean(1, keepdims=True), axis=1
                    ).max(),
                )
    diag = dict(**diags)
    for typ in ("direct", "fixed", "no_feedback", "reverse"):
        err = abs(out["pair"] - out[typ])
        diag[typ + "_diff"] = err.max()
        diag[typ + "_count"] = int((err.max(1) > 1e-10).sum())
    if not diag["direct_diff"] < 1.0e-9:
        raise ArithmeticError("control mismatch")
    return out, diag


def target(c, tau, power, d):
    # Free or projected direct model. 12 validation profiles per predictor.
    g = {0.25: 0.8, 0.5: 1.0, 0.75: 1.2}[d]
    t = 0.04 if tau else 0.0
    return sm(g * np.log((1 - t) * c + t * 0.25) + (0.0 if power == 1 else 0.11) * (c - 0.25))


def candidates(p, m, E, w, chosen=None):
    """Explicit research controls. They do not participate in pair selection."""
    ceiling = margin(p) + np.log(4.0)
    for key, u, c, sh in _grid(
        m, E, w, chosen=chosen["pair"] if chosen else None, compare=bool(chosen), unique=False
    ):
        _, cap, power, beta, eta = key
        for typ in ("pair", "direct") if chosen else ("pair",):
            z = finish(m, c, E, u, sh, cap, power, beta, eta, typ)
            yield typ, key, limit(z, ceiling)
    for i, u in enumerate(weights(w, len(p))):
        c = pooled(E, u)
        for d, tau, power in itertools.product(D, T, P):
            key = (i, d, tau, power)
            if chosen and all(key != chosen[tag][:4] for tag in ["joint", "ball"]):
                continue
            a = target(c, tau, power, d)
            z = box(p, m, a)
            u0 = bound(p, top(p, a))
            for b in B:
                for tag in ["joint", "ball"]:
                    if chosen and key + (b,) != chosen[tag]:
                        continue
                    # Allow Ball to use the same envelope endpoint as the no-action choice.
                    v = (
                        (1.0 - b) * m + b * z
                        if tag == "joint"
                        else sm((1 - b) * np.log(m) + b * np.log(u0))
                    )
                    yield tag, key + (b,), v


def cumulative(p, m, E, w, y):
    ceiling = margin(p) + np.log(4.0)
    theta = select_pair(m[VALID], E[VALID], w, y[VALID], ceiling[VALID])
    return apply(m[TEST], E[TEST], w, theta, ceiling[TEST])
