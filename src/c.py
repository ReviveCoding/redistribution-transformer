"""v0.1c two-step redistribution with feedback from the first transfer."""

import itertools
import numpy as np
from common.data import TRAIN, VALID, TEST
from common.selection import risk, TIE, ROWS
from common.accelerator import pair_scores
from common.experts import CHANNELS as CHANNELS
from common.math_ops import sm, top, bound, box, margin

# All nonempty proper subsets of four classes. The winner mask leaves seven cuts.
CUTS = ((np.arange(1, 15)[:, None] >> np.arange(4)) & 1).astype(float)
SCALE_KEYS = (0.25, 0.5, 0.75)
SMOOTHING_KEYS = (0.0, 0.002)
POWERS = (1, 3)
CAPS = (0.125, 0.25, 0.5)
RATES = (2.0, 8.0)
BLENDS = (0.0, 0.25, 0.5, 1.0)


def norm(v):
    return v / np.maximum(v.sum(1, keepdims=True), 1e-200)


def ordered(d, e):
    """Couple donors and recipients in class order. Only a 2 by 2 split has a free edge."""
    a = norm(d)
    b = norm(e)
    plan = a[:, :, None] * b[:, None, :]
    two_by_two = ((a > 0).sum(1) == 2) & ((b > 0).sum(1) == 2)
    if two_by_two.any():
        rows = np.flatnonzero(two_by_two)
        src0, src1 = np.where(a[rows] > 0)[1].reshape(-1, 2).T
        dst0, dst1 = np.where(b[rows] > 0)[1].reshape(-1, 2).T
        send0 = a[rows, src0]
        send1 = a[rows, src1]
        need0 = b[rows, dst0]
        need1 = b[rows, dst1]
        # Subtract the smaller pair to limit cancellation in the cross edge.
        cross = np.where(send0 + need0 <= send1 + need1, send0 - need0, need1 - send1)
        plan[rows, src0, dst0] = np.minimum(send0, need0)
        plan[rows, src1, dst1] = np.minimum(send1, need1)
        plan[rows, src0, dst1] = np.maximum(0.0, cross)
        plan[rows, src1, dst0] = np.maximum(0.0, -cross)
    return plan


FAMILY = ("pair", "marginal", "static")


def normalize(x):
    return x / np.maximum(1e-100, x.sum(1, keepdims=True))


def pooled(E, w):
    return np.einsum("nec,ne->nc", E, w)


def proposal(p, c, cap, power, mask, eta, limit=None):
    mass = p @ CUTS.T
    estimate = c @ CUTS.T
    if limit is not None:
        estimate = np.maximum(estimate, limit @ CUTS.T)
    base_mass = np.where(mask, mass, 0.5)
    target_mass = np.where(mask, estimate, 0.5)
    debit = np.clip(
        (base_mass - target_mass) / (base_mass * (1.0 - target_mass).clip(1.0e-30)), 0.0, cap
    )
    gain = -np.log1p(-debit * base_mass) + np.log1p(-debit) * target_mass
    score = (np.maximum(gain, 0.0) ** power) * mask
    weights = score / (score.sum(1, keepdims=True) + eta**power)
    scaled = weights / (1.0 - debit * base_mass)
    out = p * (1.0 + (scaled * debit * base_mass).sum(1, keepdims=True) - (scaled * debit) @ CUTS)
    return out


def evidence(p, E):
    ratio = (E - p[:, None, :]) / (E + p[:, None, :])
    return (-ratio).clip(0), ratio.clip(0)


def first_transfer(p, c, cap, power, beta, risk, E, *, compare=True, cache=None):
    """Return the intermediate distribution, eligible cuts and expert messages."""
    if cache is None:
        mask = CUTS[:, p.argmax(1)].T == 0.0
        first = proposal(p, c, cap, power, mask, risk)
        minus, plus = evidence(p, E)
    else:
        mask, first, minus, plus = cache
    x = (1.0 - beta) * p + beta * first
    send = (p - x).clip(0)
    need = (x - p).clip(0)
    size = np.minimum(send.sum(1), need.sum(1))
    a = normalize(send)
    b = normalize(need)
    # Dampen feedback when the first step moves little mass.
    damping = (size / (size + 0.005))[:, None]
    plan = ordered(a, b)
    coupling = plan * size[:, None, None]
    reconstructed = p - coupling.sum(2) + coupling.sum(1)
    if not np.max(abs(reconstructed - x)) < 1e-9:
        raise ArithmeticError("coupling mismatch")
    pair = (minus * ((plan @ plus.transpose(0, 2, 1)).transpose(0, 2, 1))).sum(2) * damping

    eligible = mask & ((need > 0.0).astype(float) @ CUTS.T == 0.0)
    if not compare:
        return x, eligible, {"pair": pair}
    # The independent coupling preserves the two marginals but drops edge identity.
    independent = (minus * a[:, None]).sum(2) * (plus * b[:, None]).sum(2) * damping

    # For two donors and two recipients, one scalar recovers the ordered coupling.
    def signed(a):
        i = np.argmax(a > 0.0, 1)
        j = 3 - np.argmax(a[:, ::-1] > 0.0, 1)
        return np.eye(4)[i] - np.eye(4)[j], a[np.arange(len(a)), i, None]

    src_sign, src_mass = signed(a)
    dst_sign, dst_mass = signed(b)
    rho = np.minimum(src_mass, dst_mass) - src_mass * dst_mass
    two_by_two = ((a > 0).sum(1) == 2) & ((b > 0).sum(1) == 2)
    compact = independent + (
        damping * two_by_two[:, None] * rho
        * (minus * src_sign[:, None]).sum(2)
        * (plus * dst_sign[:, None]).sum(2)
    )
    if not abs(compact - pair).max() < 1e-8:
        raise ArithmeticError("pair message mismatch")
    messages = {
        "pair": pair,
        "marginal": independent,
        "direct": compact,
        "static": np.zeros_like(independent),
        "static2": np.zeros_like(independent),
    }
    return x, eligible, messages


def finish(p, c, E, w, shared, cap, power, beta, eta, mode, reverse=False):
    if beta == 0.0:
        return p
    x, eligible, messages = shared
    weights_after = normalize(w * np.exp(((-1.0 if reverse else 1.0) * eta) * messages[mode]))
    updated_mix = pooled(E, weights_after)
    # The larger donor mass gives the lower expected gain across the two estimates.
    y = (1.0 - beta) * x + beta * proposal(
        x, updated_mix, cap, power, eligible, 0.003 if mode == "static2" else 0.001, c
    )
    return y


def weights(w, n):
    equal_prior = np.r_[np.ones(5) * 0.2, 0.0]
    return [
        np.broadcast_to(prior, (n, 6)) for prior in [equal_prior, 0.5 * (equal_prior + w)]
    ]


def _grid(p, E, w, *, compare=False, chosen=None, unique=True):
    # All zero-blend candidates return p. Keep the first to preserve tie order.
    mask = CUTS[:, p.argmax(1)].T == 0.0
    minus, plus = evidence(p, E)
    for prior_id, prior in enumerate(weights(w, len(p))):
        mixture = pooled(E, prior)
        for cap, power in itertools.product(CAPS, POWERS):
            if chosen is not None and tuple(chosen[:3]) != (prior_id, cap, power):
                continue
            first = proposal(p, mixture, cap, power, mask, 0.001)
            for beta in BLENDS:
                base = (prior_id, cap, power, beta)
                if chosen is not None and tuple(chosen[:4]) != base:
                    continue
                if unique and chosen is None and beta == 0 and base != (0, 0.125, 1, 0.0):
                    continue
                state = first_transfer(
                    p, mixture, cap, power, beta, 0.001, E,
                    compare=compare, cache=(mask, first, minus, plus),
                )
                for eta in RATES:
                    key = base + (eta,)
                    if chosen is not None and key != tuple(chosen):
                        continue
                    if unique and chosen is None and not beta and eta != 2.0:
                        continue
                    yield key, prior, mixture, state


def limit(z, ceiling):
    return z if ceiling is None else sm(-np.minimum(margin(z), ceiling))


def select_policies(p, E, w, y, *, family=FAMILY, ceiling=None):
    """Select the lowest-risk policy for each feedback rule in validation order."""
    if len(p) != TRAIN or len(y) != TRAIN:
        raise ValueError("invalid validation split")
    baseline = -np.log(p[ROWS, y])
    best = dict.fromkeys(family, np.inf)
    policies = {}
    for key, prior, mixture, state in _grid(p, E, w, compare=tuple(family) != ("pair",)):
        _, cap, power, beta, eta = key
        for mode in family:
            kind = "static2" if mode == "static" and eta == 8.0 else mode
            prediction = limit(
                finish(p, mixture, E, prior, state, cap, power, beta, eta, kind), ceiling
            )
            score = risk(-np.log(prediction[ROWS, y]), baseline)
            if score < best[mode] - TIE:
                best[mode] = score
                policies[mode] = key
    return policies


PROFILES = tuple(itertools.product(range(2), CAPS, POWERS))
PAIR_KEYS = ((0, CAPS[0], POWERS[0], 0.0, RATES[0]),) + tuple(
    (*profile, beta, eta) for profile in PROFILES for beta in BLENDS[1:] for eta in RATES
)


def native_probabilities(p, E, w, y, ceiling):
    priors = weights(w, 1)
    table = np.array([(*priors[i][0], cap, power) for i, cap, power in PROFILES])
    return pair_scores(p, E, table, BLENDS[1:], RATES, y, ceiling)


def select_pair(p, E, w, y, ceiling=None):
    probabilities = native_probabilities(p, E, w, y, ceiling)
    if probabilities is not None:
        base = -np.log(p[ROWS, y])
        scores = risk(-np.log(probabilities), base)
        # A near tie can change the selected policy. Recompute those grids in NumPy.
        distance = np.abs(scores - scores.min())
        if not np.any((distance > 0.0) & (distance <= 4 * TIE)):
            best = 0
            for i, score in enumerate(scores):
                if score < scores[best] - TIE:
                    best = i
            return PAIR_KEYS[best]
    return select_policies(p, E, w, y, family=("pair",), ceiling=ceiling)["pair"]


def _check_steps(p, x, y, c):
    rows = np.arange(len(p))
    top_class = p.argmax(1)
    max_gap = max_fraction = 0.0
    for before, after in [(p, x), (x, y)]:
        log_ratio = np.log(after / before)
        gap = log_ratio[rows, top_class, None] - log_ratio
        max_gap = max(max_gap, gap.max())
        max_fraction = max(max_fraction, (1.0 - after / before).max())
        if not (gap.min() > -1.0e-9 and max_gap <= np.log(2.0) + 1e-9 and max_fraction <= 0.5 + 1.0e-9):
            raise ArithmeticError("invalid transport step")
        if not abs(after.sum(1) - 1.0).max() < 1e-10:
            raise ArithmeticError("transport lost mass")
    gain = (np.log(y / p) * c).sum(1)
    reexport = np.minimum((x - p).clip(0.0), (x - y).clip(0.0)).max()
    if not (reexport < 1e-10 and gain.min() >= -1.0e-9):
        raise ArithmeticError("re-export or negative expected gain")
    return max_gap, max_fraction, reexport, gain.min()


def apply(p, E, w, theta, ceiling=None):
    """Apply the selected pair policy and check both transfers before clipping."""
    prior_id, cap, power, beta, eta = theta
    if beta == 0.0:
        return limit(p.copy(), ceiling)
    prior = weights(w, len(p))[int(prior_id)]
    mixture = pooled(E, prior)
    state = first_transfer(p, mixture, cap, int(power), beta, 0.001, E, compare=False)
    prediction = finish(p, mixture, E, prior, state, cap, int(power), beta, eta, "pair")
    _check_steps(p, state[0], prediction, mixture)
    return limit(prediction, ceiling)


def evaluate_controls(p, E, w, args):
    """Compare feedback rules at fixed parameters and measure re-export and gain."""
    out = {}
    diagnostics = {}
    for mode, params in args.items():
        prior_id, cap, power, beta, eta = params
        prior = weights(w, len(p))[prior_id]
        mixture = pooled(E, prior)
        state = first_transfer(p, mixture, cap, power, beta, 0.001, E)
        x, _, messages = state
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
        for tag, feedback_mode in modes:
            y = finish(
                p, mixture, E, prior, state, cap, power, beta, eta, feedback_mode, tag == "reverse"
            )
            out[tag] = y
            step, debit, reexport, gain = _check_steps(p, x, y, mixture)
            if tag == "pair":
                diagnostics = dict(
                    step=step,
                    debit=debit,
                    reexport=reexport,
                    min_gain=gain,
                    msg_error=abs(messages["pair"] - messages["direct"]).max(),
                    message_changed=int(
                        (abs(messages["pair"] - messages["marginal"]).max(1) > 1.0e-10).sum()
                    ),
                    active1=int((abs(x - p).max(1) > 1e-10).sum()),
                    active2=int((abs(y - x).max(1) > 1e-10).sum()),
                    norm=np.linalg.norm(
                        np.log(y / p) - np.log(y / p).mean(1, keepdims=True), axis=1
                    ).max(),
                )
    for feedback_mode in ("direct", "fixed", "no_feedback", "reverse"):
        err = abs(out["pair"] - out[feedback_mode])
        diagnostics[feedback_mode + "_diff"] = err.max()
        diagnostics[feedback_mode + "_count"] = int((err.max(1) > 1e-10).sum())
    if not diagnostics["direct_diff"] < 1.0e-9:
        raise ArithmeticError("control mismatch")
    return out, diagnostics


def target(c, tau, power, d):
    # Each predictor has 12 combinations of scale, smoothing and power.
    scale = {0.25: 0.8, 0.5: 1.0, 0.75: 1.2}[d]
    smoothing = 0.04 if tau else 0.0
    return sm(
        scale * np.log((1 - smoothing) * c + smoothing * 0.25)
        + (0.0 if power == 1 else 0.11) * (c - 0.25)
    )


def candidates(p, m, E, w, chosen=None):
    """Yield control predictions separately from the policy search."""
    ceiling = margin(p) + np.log(4.0)
    for key, prior, mixture, state in _grid(
        m, E, w, chosen=chosen["pair"] if chosen else None, compare=bool(chosen), unique=False
    ):
        _, cap, power, beta, eta = key
        for mode in ("pair", "direct") if chosen else ("pair",):
            projected = finish(m, mixture, E, prior, state, cap, power, beta, eta, mode)
            yield mode, key, limit(projected, ceiling)
    for prior_id, prior in enumerate(weights(w, len(p))):
        mixture = pooled(E, prior)
        for d, tau, power in itertools.product(SCALE_KEYS, SMOOTHING_KEYS, POWERS):
            key = (prior_id, d, tau, power)
            if chosen and all(key != chosen[tag][:4] for tag in ["joint", "ball"]):
                continue
            direct = target(mixture, tau, power, d)
            projected = box(p, m, direct)
            ball = bound(p, top(p, direct))
            for blend in BLENDS:
                for tag in ["joint", "ball"]:
                    if chosen and key + (blend,) != chosen[tag]:
                        continue
                    # At zero blend both controls start at the margin envelope.
                    prediction = (
                        (1.0 - blend) * m + blend * projected
                        if tag == "joint"
                        else sm((1 - blend) * np.log(m) + blend * np.log(ball))
                    )
                    yield tag, key + (blend,), prediction


def cumulative(p, m, E, w, y):
    ceiling = margin(p) + np.log(4.0)
    theta = select_pair(m[VALID], E[VALID], w, y[VALID], ceiling[VALID])
    return apply(m[TEST], E[TEST], w, theta, ceiling[TEST])


# Names used by the original analysis scripts.
kick = first_transfer
select2 = select_policies
final2 = evaluate_controls
M, D, T, P, B = CUTS, SCALE_KEYS, SMOOTHING_KEYS, POWERS, BLENDS
