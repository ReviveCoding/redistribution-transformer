"""Pack and load the coefficients and tree ensembles shared by a training prefix."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .data import HOME


def pack_trees(models):
    """Pack CatBoost symmetric trees with at most four binary splits."""
    if not models:
        return np.array([0.0])
    if len(models) != 5:
        raise ValueError("expected Tree, Offset and three ordinal models")
    tests = {}
    body = []
    with TemporaryDirectory() as temp:
        path = Path(temp) / "trees.json"
        for model, channels in zip(models, (4, 4, 1, 1, 1), strict=True):
            model.save_model(str(path), format="json")
            tree_set = json.loads(path.read_text())
            scale, bias = tree_set["scale_and_bias"]
            if scale != 1 or any(bias):
                raise ValueError("nontrivial scale/bias")
            trees = tree_set["oblivious_trees"]
            body.append(len(trees))
            leaves = iter(model.get_leaf_values())
            for tree in trees:
                bits = []
                for split in tree["splits"] or ():
                    if split["split_type"] != "FloatFeature":
                        raise ValueError("expected a numeric split")
                    key = (split["float_feature_index"], float(np.float32(split["border"])))
                    bits.append(tests.setdefault(key, 1 + len(tests)))
                if len(bits) > 4 or len(tests) >= 4096:
                    raise ValueError("tree pack capacity exceeded")
                body.extend(bits + [0] * (4 - len(bits)))
                leaf_count = channels * (1 << len(bits))
                body.extend(next(leaves) for _ in range(leaf_count))
                body.extend([0.0] * (16 * channels - leaf_count))
            if next(leaves, None) is not None:
                raise ValueError("unconsumed leaf values")
    return np.r_[len(tests), np.asarray(list(tests)).ravel(), body]


def save_pack(path, flow, residual, trees, mix, strict, theta, cumulative=None):
    shared, index = np.unique(np.vstack([flow[:, 2:], residual.ravel()]), axis=0, return_inverse=True)
    np.savez_compressed(
        path,
        heads=flow[:, :2],
        matrix=shared,
        index=index.ravel(),
        trees=trees,
        mix=mix,
        strict=strict,
        theta=theta,
        **({} if cumulative is None else {"cumulative": cumulative}),
    )


def load_pack(stem, *, full=False, folder=HOME / "models"):
    with np.load(folder / (stem + ".npz"), allow_pickle=False) as f:
        index = f["index"]
        matrix = f["matrix"]
        pack = {"flow": np.column_stack((f["heads"], matrix[index[:3]]))}
        if full:
            trees = f["trees"]
            pack["params"] = np.r_[trees[0], matrix[index[3]], trees[1:]]
            for key in ("mix", "strict", "theta"):
                pack[key] = f[key]
            if "cumulative" in f:
                pack["cumulative"] = f["cumulative"]
    return pack
