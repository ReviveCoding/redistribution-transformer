"""Train the six RDT variants on synthetic four-class data."""

import os
import numpy as np

from common.data import PREFIX, SEEDS, VALID, TEST
from common.experts import CHANNELS, experts
from common.math_ops import fit, margin, prepare, sm, top
from common.models import pack_trees
from common.validation import check, envelope, requested
from src import a, b, c
from src.check import check_projection, check_ties, _score_grid
from src.frozen import Frozen
from src.check_free import check_free
from src.parity import agreement, native_outputs


def synthetic(seed=2026):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(PREFIX + 65, 6)).astype(np.float32)
    signal = x @ rng.normal(scale=0.55, size=(6, 4))
    truth = sm(signal)
    labels = np.array([rng.choice(4, p=row) for row in truth])
    z = signal + rng.normal(scale=0.65, size=signal.shape)
    q = sm(0.6 * z)
    t = sm(0.8 * signal + rng.normal(scale=0.4, size=signal.shape))
    anchors = np.stack([sm(0.6 * z + rng.normal(scale=0.2, size=z.shape)) for _ in SEEDS])
    data = dict(
        x=x, z=z, q=q, t=t, anchor=anchors, stem=f"demo_{seed:04d}", y=labels[:PREFIX].copy()
    )
    # Perturb only the losing classes to keep the historical winner fixed.
    for name, scale in zip(("p22", "p23", "p24"), (0.04, 0.08, 0.12), strict=True):
        data[name] = sm(
            np.log(anchors)
            - scale * rng.random(anchors.shape) * (anchors < anchors.max(axis=-1, keepdims=True))
        )
    return data, labels[TEST].copy()


def train_and_predict(d, native):
    features = prepare(d)
    residual = fit(features.design, d["t"], d["y"], 0.06)
    trees = []
    channels, mix_weights = experts(d, features, export=trees, residual_weights=residual)
    expert_probs = np.stack([channels[name] for name in CHANNELS], axis=1)
    fits = tuple(a.candidates(d, features, residual))
    valid_labels = d["y"][VALID]
    comparisons = 0
    pack = dict(flow=[], strict=[], theta=[], cumulative=[], mix=mix_weights)
    predictions = []

    def choose(base, ceiling=None):
        nonlocal comparisons
        limit = None if ceiling is None else ceiling[VALID]
        args = base[VALID], expert_probs[VALID], mix_weights, valid_labels
        policy = c.select_policies(*args, family=("pair",), ceiling=limit)["pair"]
        if native:
            comparisons += _score_grid(*args, limit, policy)[0]
        return policy

    for k, p in enumerate(d["anchor"]):
        flow = a.train(d, k, features, fits=fits)
        first = a.predict(d, k, flow, features)
        beta = b.select(p[VALID], channels["mix"][VALID], valid_labels)
        strict = b.strict(p, channels["mix"], beta)
        floor = envelope(p, first, strict, d, k)
        history = sm(-floor)
        upper = margin(p) + np.log(4.0)
        theta = choose(p)
        cumulative = choose(history, upper)
        pack["flow"].append(flow)
        pack["strict"].append(beta)
        pack["theta"].append(theta)
        pack["cumulative"].append(cumulative)
        out = dict(
            a=first[TEST],
            b_free=channels["mix"][TEST],
            b_winner=top(p[TEST], channels["mix"][TEST]),
            b_strict=strict[TEST],
            c=c.apply(p[TEST], expert_probs[TEST], mix_weights, theta),
            c_cumulative=c.apply(
                history[TEST], expert_probs[TEST], mix_weights, cumulative, upper[TEST]
            ),
        )
        check(p[TEST], out, floor[TEST])
        predictions.append(out)

    expected = {name: np.stack([r[name] for r in predictions]) for name in requested("P", None)}
    if native:
        forest = pack_trees(trees)
        pack["params"] = np.r_[forest[0], residual.ravel(), forest[1:]]
        inputs = {key: d[key][TEST] for key in ("x", "z", "q", "t")}
        inputs.update({key: d[key][:, TEST] for key in ("anchor", "p22", "p23", "p24")})
        engine = Frozen(native)
        model = engine.prepare(pack)
        direct = native_outputs(engine, model, inputs, tuple(expected))
        actual = engine.select(inputs, model, tuple(expected))
        for name, ref in expected.items():
            np.testing.assert_allclose(actual[name], ref, atol=1e-10, rtol=0, err_msg=name)
            agreement(ref, actual[name], name)
            agreement(ref, direct[name], name)
            single = engine.select(inputs, model, (name,))[name]
            np.testing.assert_array_equal(single, actual[name])
        print(f"Python and C++ agree on {comparisons} candidate checks and all six outputs.")
    return expected


def main():
    check_projection()
    check_ties()
    data, truth = synthetic()
    native = os.environ.get("RDT_KERNELS")
    if native:
        check_free(native)
    outputs = train_and_predict(data, native)
    if not native:
        print("Python checks only. C++ parity was skipped.")
    print("Synthetic evaluation only (65 rows, three anchors)")
    print(f"{'Output':<15} {'NLL':>9} {'Winner changes':>16}")
    for name, prob in outputs.items():
        nll = -np.log(prob[:, np.arange(len(truth)), truth]).mean()
        changed = np.count_nonzero(prob.argmax(-1) != data["anchor"][:, TEST].argmax(-1))
        print(f"{name:<15} {nll:9.6f} {changed:16d}")


if __name__ == "__main__":
    main()
