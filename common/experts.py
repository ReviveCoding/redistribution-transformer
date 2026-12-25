"""Fit the six expert channels and the validation mixture for v0.1b and v0.1c."""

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
        has_rows = len(x) > n
        if not has_rows and export is None:
            continue
        models = fitted(x[:n], y[:n], seed, t[:n], stats)
        if n == PREFIX and export is not None:
            export.extend(models)
        if not has_rows:
            continue
        pool = Pool(x[rows], thread_count=1)
        for name, model in zip(("Tree", "Offset"), models[:2], strict=True):
            scores = model.predict(pool, prediction_type="RawFormulaVal", thread_count=1)
            if name == "Offset":
                scores += lp(t[rows])
            channels[name].append(sm(scores))
        threshold_probs = [m.predict_proba(pool, thread_count=1)[:, 1] for m in models[2:]]
        survival = np.sort(np.stack(threshold_probs, axis=1), axis=1)[:, ::-1]
        ordinal = np.maximum(
            -np.diff(np.c_[np.ones(len(survival)), survival, np.zeros(len(survival))], axis=1), 0.0005
        )
        ordinal /= ordinal.sum(axis=1, keepdims=True)
        channels["Ordinal"].append(ordinal)
    return {name: np.vstack(blocks) for name, blocks in channels.items()}


class SharedTrees:
    """Reuse the first fit for model reconstruction and policy checks.

    Later calls must match the seed and the 600-row prefix. The cache omits
    all predictions on the evaluation split.
    """

    def __init__(self):
        self.saved = None
        self.stats = {"fits": 0, "hits": 0}

    def predict(self, x, y, seed, t, export):
        if self.saved is None:
            if len(x) <= PREFIX or export is not None:
                raise ValueError("expected the full prediction pass first")
            models = []
            outputs = trees(x, y, seed, t, models, stats=self.stats)
            self.saved = (
                x[:PREFIX].copy(),
                y.copy(),
                seed,
                t[:PREFIX].copy(),
                {k: v[:PREFIX].copy() for k, v in outputs.items()},
                models,
            )
            return outputs
        old_x, old_y, old_seed, old_t, channels, models = self.saved
        if seed != old_seed or not (
            np.array_equal(old_x, x) and np.array_equal(old_y, y) and np.array_equal(old_t, t)
        ):
            raise ValueError("different training data in shared verification")
        if export is not None:
            export.extend(models)
        return channels


def learn_mix(P, y, prior, r=0.025):
    """Minimize validation NLL plus a quadratic penalty on deviations from the prior."""
    from scipy.optimize import minimize

    true_class = P[np.arange(TRAIN, PREFIX), y[VALID], :]

    def obj(w):
        prob = (true_class @ w).clip(1e-30)
        return (
            -np.log(prob).mean() + r * np.sum((w - prior) ** 2),
            -(true_class / prob[:, None]).mean(0) + 2 * r * (w - prior),
        )

    result = minimize(
        obj,
        prior,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(prior),
        constraints=[dict(type="eq", fun=lambda w: w.sum() - 1.0, jac=lambda w: np.ones_like(w))],
        options={"ftol": 1e-12, "maxiter": 200},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ArithmeticError(f"mixture fit failed: {result.message}")
    w = np.maximum(result.x, 0)
    w = w / w.sum()
    return P @ w, w


def experts(d, features=None, export=None, *, residual_weights=None, shared=None):
    t = d["t"]
    y = d["y"]
    x = d["x"]
    seed = int(d["stem"][-4:])
    design = (features if features is not None else prepare(d)).design
    if y.shape != (PREFIX,):
        raise ValueError("evaluation targets must be removed before fitting")
    tree = (
        (trees if shared is None else shared.predict)(x, y, seed, t, export)
        if len(set(y[:TRAIN])) == 4
        else dict.fromkeys(["Tree", "Offset", "Ordinal"], t)
    )
    if residual_weights is None:
        residual_weights = fit(design, t, y, 0.06)
    residual = sm(lp(t) + design @ residual_weights)
    channels = {"t": t, **tree, "residual": residual, "uniform": np.full_like(t, 0.25)}
    stacked = np.stack([channels[name] for name in CHANNELS], axis=2)
    blend, weights = learn_mix(stacked, y, np.array([0.5, 0.1, 0.1, 0.1, 0.2, 0.0]))
    channels["mix"] = blend
    return channels, weights
