"""Expert training shared by b and c. Fit each ensemble once per input."""

import numpy as np

from .data import TRAIN, PREFIX, VALID, TEST
from .math_ops import prepare, fit, lp, sm

CHANNELS = ("t", "Tree", "Offset", "Ordinal", "residual", "uniform")


def trees(x, y, seed, t, export=None, *, stats=None):
    from .tree_fit import fitted, Pool

    if stats is None:
        stats = {"fits": 0, "hits": 0}
    channels = {name: [t[:TRAIN]] for name in ("Tree", "Offset", "Ordinal")}
    for n, rows in ((TRAIN, VALID), (PREFIX, TEST)):
        predict = len(x) > n
        if not predict and export is None:
            continue
        models = fitted(x[:n], y[:n], seed, t[:n], stats)
        if n == PREFIX and export is not None:
            export.extend(models)
        if not predict:
            continue
        target = Pool(x[rows], thread_count=1)
        for name, model in zip(("Tree", "Offset"), models[:2], strict=True):
            scores = model.predict(target, prediction_type="RawFormulaVal", thread_count=1)
            if name == "Offset":
                scores += lp(t[rows])
            channels[name].append(sm(scores))
        raw = [m.predict_proba(target, thread_count=1)[:, 1] for m in models[2:]]
        c = np.sort(np.stack(raw, axis=1), axis=1)[:, ::-1]
        ordinal = np.maximum(-np.diff(np.c_[np.ones(len(c)), c, np.zeros(len(c))], axis=1), 0.0005)
        ordinal /= ordinal.sum(axis=1, keepdims=True)
        channels["Ordinal"].append(ordinal)
    return {name: np.vstack(blocks) for name, blocks in channels.items()}


class SharedTrees:
    """Share one group's fits with its reconstruction and independent policy audit.

    Only the training prefix, validation predictions and export models survive
    the first call. No evaluation examples or evaluation labels are carried.
    """

    def __init__(self):
        self.saved = None
        self.stats = {"fits": 0, "hits": 0}

    def predict(self, x, y, seed, t, export):
        if self.saved is None:
            if len(x) <= PREFIX or export is not None:
                raise ValueError("expected the full prediction pass first")
            models = []
            h = trees(x, y, seed, t, models, stats=self.stats)
            self.saved = (
                x[:PREFIX].copy(),
                y.copy(),
                seed,
                t[:PREFIX].copy(),
                {k: v[:PREFIX].copy() for k, v in h.items()},
                models,
            )
            return h
        X, Y, S, T, channels, models = self.saved
        if seed != S or not (np.array_equal(X, x) and np.array_equal(Y, y) and np.array_equal(T, t)):
            raise ValueError("different training data in shared verification")
        if export is not None:
            export.extend(models)
        return channels


def learn_mix(P, y, prior, r=0.025):
    # Convex in probabilities, with a mild ridge penalty toward the existing teacher.
    from scipy.optimize import minimize

    G = P[np.arange(TRAIN, PREFIX), y[VALID], :]

    def obj(w):
        yhat = (G @ w).clip(1e-30)
        return -np.log(yhat).mean() + r * np.sum((w - prior) ** 2), -(G / yhat[:, None]).mean(
            0
        ) + 2 * r * (w - prior)

    ans = minimize(
        obj,
        prior,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(prior),
        constraints=[dict(type="eq", fun=lambda w: w.sum() - 1.0, jac=lambda w: np.ones_like(w))],
        options={"ftol": 1e-12, "maxiter": 200},
    )
    if not ans.success or not np.isfinite(ans.x).all():
        raise ArithmeticError(f"mixture fit failed: {ans.message}")
    w = np.maximum(ans.x, 0)
    w = w / w.sum()
    return P @ w, w


def experts(d, features=None, export=None, *, residual_weights=None, shared=None):
    t = d["t"]
    y = d["y"]
    x = d["x"]
    seed = int(d["stem"][-4:])
    B = (features if features is not None else prepare(d)).design
    if y.shape != (PREFIX,):
        raise ValueError("evaluation targets must be removed before fitting")
    tree = (
        (trees if shared is None else shared.predict)(x, y, seed, t, export)
        if len(set(y[:TRAIN])) == 4
        else dict.fromkeys(["Tree", "Offset", "Ordinal"], t)
    )
    if residual_weights is None:
        residual_weights = fit(B, t, y, 0.06)
    residual = sm(lp(t) + B @ residual_weights)
    h = {"t": t, **tree, "residual": residual, "uniform": np.full_like(t, 0.25)}
    P = np.stack([h[q] for q in CHANNELS], axis=2)
    blend, w = learn_mix(P, y, np.array([0.5, 0.1, 0.1, 0.1, 0.2, 0.0]))
    h["mix"] = blend
    return h, w
