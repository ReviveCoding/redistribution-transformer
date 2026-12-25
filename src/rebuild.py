"""Reconstruct the archived model packs from their training prefixes."""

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
    data = read_training(f)
    features = prepare(data)
    models = []
    residual = fit(features.design, data["t"], data["y"], 0.06)
    channels, mix_weights = experts(
        data, features, export=models, residual_weights=residual, shared=shared
    )
    fits = tuple(a.candidates(data, features, residual))
    expert_probs = np.stack([channels[name][VALID] for name in CHANNELS], 1)
    flow = []
    strict = []
    theta = []
    cumulative = []
    for k in range(len(SEEDS)):
        weights = a.train(data, k, features, fits=fits)
        flow.append(weights)
        p = data["anchor"][k]
        free = channels["mix"]
        y = data["y"][VALID]
        beta = b.select(p[VALID], free[VALID], y)
        strict.append(beta)
        theta.append(c.select_pair(p[VALID], expert_probs, mix_weights, y))
        if has_history:
            first = a.predict(data, k, weights, features)
            floor = envelope(p, first, b.strict(p, free, beta), data, k)
            cumulative.append(
                c.select_pair(
                    sm(-floor[VALID]), expert_probs, mix_weights, y, margin(p[VALID]) + np.log(4.0)
                )
            )
    save_pack(
        folder / f.name,
        np.stack(flow),
        residual,
        pack_trees(models),
        mix_weights,
        strict,
        theta,
        cumulative or None,
    )


def _verify_group(files, *, shared=None):
    f = files[0]
    with TemporaryDirectory() as tmp:
        rebuild(f, Path(tmp), shared=shared)
        archived = load_pack(f.stem, full=True)
        rebuilt = load_pack(f.stem, full=True, folder=Path(tmp))
        if archived.keys() != rebuilt.keys():
            raise ValueError(f.stem)
        for key in archived:
            tolerance = 1e-12 if key in ("params", "flow", "mix") else 0.0
            np.testing.assert_allclose(
                archived[key], rebuilt[key], atol=tolerance, rtol=0, equal_nan=False, err_msg=f"{f.stem} {key}"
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
