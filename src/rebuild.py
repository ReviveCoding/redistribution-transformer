"""Rebuild the packaged model parameters from the shared prefixes for verification."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.data import STAGES, VALID, SEEDS, read_training
from common.math_ops import fit, prepare, sm, margin
from common.models import load_pack, save_pack, pack_trees
from common.experts import CHANNELS, experts
from common.validation import envelope
from src import a, b, c
from src.run import groups
from common.execution import map_groups


def rebuild(f, folder, *, shared=None):
    has_history = f.parent.name == "P"
    d = read_training(f)
    features = prepare(d)
    models = []
    residual = fit(features.design, d["t"], d["y"], 0.06)
    h, w = experts(d, features, export=models, residual_weights=residual, shared=shared)
    fits = tuple(a.candidates(d, features, residual))
    E = np.stack([h[q][VALID] for q in CHANNELS], 1)
    flow = []
    strict = []
    theta = []
    cumulative = []
    for k in range(len(SEEDS)):
        weights = a.train(d, k, features, fits=fits)
        flow.append(weights)
        p = d["anchor"][k]
        free = h["mix"]
        y = d["y"][VALID]
        beta = b.select(p[VALID], free[VALID], y)
        strict.append(beta)
        theta.append(c.select_pair(p[VALID], E, w, y))
        if has_history:
            first = a.predict(d, k, weights, features)
            low = envelope(p, first, b.strict(p, free, beta), d, k)
            cumulative.append(c.select_pair(sm(-low[VALID]), E, w, y, margin(p[VALID]) + np.log(4.0)))
    save_pack(
        folder / f.name,
        np.stack(flow),
        residual,
        pack_trees(models),
        w,
        strict,
        theta,
        cumulative or None,
    )


def _verify_group(files, *, shared=None):
    f = files[0]
    with TemporaryDirectory() as tmp:
        rebuild(f, Path(tmp), shared=shared)
        old = load_pack(f.stem, full=True)
        new = load_pack(f.stem, full=True, folder=Path(tmp))
        if old.keys() != new.keys():
            raise ValueError(f.stem)
        for key in old:
            tol = 1e-12 if key in ("params", "flow", "mix") else 0.0
            np.testing.assert_allclose(
                old[key], new[key], atol=tol, rtol=0, equal_nan=False, err_msg=f"{f.stem} {key}"
            )
    return f.stem


def check_count(models):
    done = set(models)
    if len(done) != 72:
        raise ValueError("incomplete rebuild")
    print(f"reconstructed {len(done)} model packs")


def main():
    check_count(map_groups(_verify_group, groups(STAGES)))


if __name__ == "__main__":
    main()
