"""Regression tests for input reconstruction, projections, controls and native inference."""

import sys
import os
import csv
import hashlib
from pathlib import Path
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.data import ROOT, read_input, VALID, TEST, PREFIX, paths
from common.experts import CHANNELS, experts
from common.math_ops import sm, box, margin, prepare, realize, top, winner, joint
from common.models import load_pack
from src import c as relay
from src.run import predict, groups
from src import a as flow, b as calibrated
from common.data import STAGES, read_training
from common.selection import ROWS, TIE, risk
from common.validation import envelope
from common.execution import map_groups
from src.frozen import Frozen
from src.check_free import check_free


def require(ok, reason):
    if not ok:
        raise AssertionError(reason)


def check_storage():
    count = 0
    with (ROOT / "results/input_hashes.csv").open() as source:
        for entry in csv.DictReader(source):
            f = ROOT / "inputs" / entry["stage"] / (entry["model"] + ".npz")
            d = read_input(f)
            hasher = hashlib.sha256()
            for k, a in sorted(d.items()):
                hasher.update(str((k, a.dtype.str, a.shape)).encode())
                hasher.update(a.tobytes())
            if hasher.hexdigest() != entry["sha256"] or len(d) != int(entry["arrays"]):
                raise ValueError(f)
            count += len(d)
    require(count == 924, "incomplete array set")
    print(count, "input arrays verified")


def check_paths():
    f = next(p for p in paths("P") if p.stem.startswith("family"))
    d = read_input(f, metadata=False)
    truth = d["y"][TEST].copy()
    d["y"] = d["y"][:PREFIX].copy()
    d["stem"] = f.stem
    features = prepare(d)
    channels, mix_weights = experts(d, features)
    expert_probs = np.stack([channels[k] for k in CHANNELS], axis=1)
    p = d["anchor"][0]
    policies = relay.select_policies(p[VALID], expert_probs[VALID], mix_weights, d["y"][VALID])
    full, diag = relay.evaluate_controls(p[TEST], expert_probs[TEST], mix_weights, policies)
    np.testing.assert_array_equal(
        full["pair"], relay.apply(p[TEST], expert_probs[TEST], mix_weights, policies["pair"])
    )
    require(diag["direct_diff"] < 1e-9, "direct control mismatch")
    require(
        set(full) == {"pair", "direct", "fixed", "no_feedback", "reverse", "marginal", "static"},
        "missing control",
    )
    model = load_pack(f.stem, full=True)
    np.testing.assert_array_equal(policies["pair"], model["theta"][0])
    predictions = list(predict(f, "P"))
    for mode in predictions[0][1]:
        for (seed, part, targets), (seed2, all_results, _) in zip(
            predict(f, "P", mode), predictions, strict=True
        ):
            require(seed == seed2 and list(part) == [mode], "output selector")
            np.testing.assert_array_equal(truth, targets)
            np.testing.assert_array_equal(part[mode], all_results[mode])
    first = predictions[0][1]["a"]
    inputs = (p[TEST], d["t"][TEST], d["q"][TEST], features.z[TEST], first)
    trace, history = realize(*inputs, audit=True)
    require(len(history) == 2, "transport trace")
    np.testing.assert_array_equal(trace, realize(*inputs))
    print("selectors, controls and transport trace verified")


def check_projection():
    rng = np.random.default_rng(245)
    p = sm(rng.normal(size=(4096, 4)))
    increments = rng.uniform(0, np.log(4.0), p.shape)
    increments[np.arange(len(p)), p.argmax(1)] = 0.0
    m = sm(np.log(p) - increments)
    c = sm(rng.normal(size=p.shape))
    z = box(p, m, c)
    rows = np.arange(len(p))
    top_class = p.argmax(1)
    gains = []
    for mask in range(16):
        corner = np.where((mask >> np.arange(4)) & 1, np.log(4.0), increments)
        corner[rows, top_class] = 0.0
        vertex = sm(np.log(p) - corner)
        gains.append(((c / z) * (vertex - z)).sum(1))
    require(
        np.max(gains) < 1e-10
        and (margin(z) - margin(m)).min() > -1e-10
        and (margin(z) - margin(p)).max() < np.log(4) + 1e-10,
        "KL projection or margin error",
    )
    print("4096 cases: largest first-order gain", np.max(gains))


def check_ties():
    # Both projection paths follow NumPy's first-maximum tie rule.
    p = np.array([[0.4, 0.4, 0.1, 0.1], [0.1, 0.4, 0.1, 0.4], [0.25] * 4, [0.1, 0.3, 0.3, 0.3]])
    target = np.array(
        [[0.3, 0.4, 0.2, 0.1], [0.6, 0.1, 0.2, 0.1], [0.12, 0.13, 0.25, 0.5], [0.65, 0.1, 0.2, 0.05]]
    )
    for q in (top(p, target), joint(p, target, winner(p))):
        np.testing.assert_allclose(q.sum(1), 1.0, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(np.argmax(q, 1), np.argmax(p, 1))
    print("tied maxima preserve normalization and winner")


def check_native(lib):
    check_free(lib)
    model = Frozen(lib)
    # A 65-row batch covers two 32-row tiles and the scalar tail.
    for stage, name in (("I", "vietnam_2202"), ("H", "life_2103"), ("P", "family_2101")):
        f = next(x for x in paths(stage) if x.stem == name)
        d = read_input(f, evaluation_only=True, metadata=False, history=False)
        d.pop("y")
        pack = load_pack(name, full=True)
        prepared = model.prepare(pack)

        def take(start, stop):
            return {k: (v[:, start:stop] if k == "anchor" else v[start:stop]) for k, v in d.items()}

        full, _ = model.evaluate(take(0, 65), prepared)
        blocks = [model.evaluate(take(a, b), prepared)[0] for a, b in ((0, 1), (1, 32), (32, 65))]
        np.testing.assert_array_equal(full, np.concatenate(blocks, axis=1))
        one = take(0, 1)
        one["anchor"] = np.tile(np.array([0.4, 0.4, 0.1, 0.1]), (3, 1, 1))
        test, _ = model.evaluate(one, prepared)
        for slot in (0, 8, 12, 16, 20):
            q = test[:, :, slot : slot + 4]
            np.testing.assert_allclose(q.sum(-1), 1.0, rtol=0, atol=1e-10)
            np.testing.assert_array_equal(q.argmax(-1), np.zeros((3, 1), dtype=int))
        for bad in (
            pack["params"][:-1],
            np.r_[4096.0, pack["params"][1:]],
            np.r_[np.nan, pack["params"][1:]],
        ):
            with np.testing.assert_raises(ValueError):
                model.prepare(dict(pack, params=bad))
        if pack["params"][0] > 0:
            bad = pack["params"].copy()
            bad[pack["flow"].shape[1] - 1] = d["x"].shape[1]
            with np.testing.assert_raises(ValueError):
                model.prepare(dict(pack, params=bad))
        with np.testing.assert_raises(ValueError):
            model.evaluate(dict(one, anchor=one["anchor"] * np.nan), prepared)
    print("native layout, corrupted packs, tied maxima and partial tiles verified")


def _score_grid(p, E, w, y, upper, stored):
    native_probs = relay.native_probabilities(p, E, w, y, upper)
    if native_probs is None:
        raise RuntimeError("the full grid comparison requires compiled kernels")
    targets = []
    for i, (key, u, c, state) in enumerate(relay._grid(p, E, w)):
        require(key == relay.PAIR_KEYS[i], "candidate order mismatch")
        z = relay.finish(p, c, E, u, state, *key[1:], "pair")
        targets.append(relay.limit(z, upper)[ROWS, y])
    reference = np.stack(targets)
    baseline = -np.log(p[ROWS, y])
    python_risk = risk(-np.log(reference), baseline)
    native_risk = risk(-np.log(native_probs), baseline)

    def pick(scores):
        best = 0
        for i, value in enumerate(scores):
            if value < scores[best] - TIE:
                best = i
        return relay.PAIR_KEYS[best]

    require(
        pick(python_risk) == pick(native_risk) == tuple(stored) == relay.select_pair(p, E, w, y, upper),
        "policy mismatch",
    )
    prob_error = float(np.max(abs(native_probs - reference)))
    risk_error = float(np.max(abs(python_risk - native_risk)))
    require(prob_error < 1.0e-12 and risk_error < 1.0e-12, "candidate probability or risk mismatch")
    return len(native_probs), native_probs.size, prob_error, risk_error


def _audit_group(files, *, shared=None):
    f = files[0]
    d = read_training(f)
    features = prepare(d)
    channels, mix_weights = experts(d, features, shared=shared)
    expert_probs = np.stack([channels[name][VALID] for name in CHANNELS], 1)
    pack = load_pack(f.stem, full=True)
    y = d["y"][VALID]
    counts = []
    for k, p in enumerate(d["anchor"]):
        counts.append(_score_grid(p[VALID], expert_probs, mix_weights, y, None, pack["theta"][k]))
        if f.parent.name == "P":
            first = flow.predict(d, k, pack["flow"][k], features)
            strict = calibrated.strict(p, channels["mix"], pack["strict"][k])
            low = envelope(p, first, strict, d, k)
            counts.append(
                _score_grid(
                    sm(-low[VALID]), expert_probs, mix_weights, y,
                    margin(p[VALID]) + np.log(4.0), pack["cumulative"][k],
                )
            )
    return counts


def check_grid():
    all_rows = [entry for block in map_groups(_audit_group, groups(STAGES)) for entry in block]
    report_grid(all_rows)


def report_grid(all_rows):
    require(len(all_rows) == 252, "missing policy checks")
    count, prob_counts, prob_errors, risk_errors = zip(*all_rows)
    print(
        len(all_rows),
        "policies",
        sum(count),
        "scores",
        sum(prob_counts),
        "probabilities",
        max(prob_errors),
        "max probability difference",
        max(risk_errors),
        "max risk difference",
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--grid"]:
        check_grid()
        sys.exit(0)
    check_projection()
    check_ties()
    check_storage()
    check_paths()
    if os.environ.get("RDT_KERNELS"):
        check_native(os.environ["RDT_KERNELS"])
    from src.check_runtime import check_runtime

    check_runtime(os.environ.get("RDT_KERNELS"))
