"""Run frozen RDT models on encoded rows without training data or labels."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from common.cache import build
from common.data import HOME, ROOT, SEEDS
from common.math_ops import sm
from common.models import load_pack
from src.frozen import Frozen, INPUTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Model stem from docs/weights.sha256")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.input and not (args.model and args.output):
        parser.error("--input requires --model and --output")
    if args.output and not args.input:
        parser.error("--output requires --input")
    files = {}
    for line in (ROOT / "docs/weights.sha256").read_text().splitlines():
        digest, path = line.split()
        files[Path(path).stem] = digest
    if args.model and args.model not in files:
        parser.error("Unknown model")
    engine = Frozen(build())
    rng = np.random.default_rng(2026)
    count = 0
    for stem in ([args.model] if args.model else files):
        path = HOME / "models" / (stem + ".npz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != files[stem]:
            raise ValueError(f"Weight digest mismatch for {stem}")
        model = engine.prepare(load_pack(stem, full=True))
        if args.input:
            with np.load(args.input, allow_pickle=False) as arrays:
                x = {key: arrays[key] for key in INPUTS}
            if not all(np.isfinite(v).all() for v in x.values()):
                raise ValueError("Expected finite features")
            for k in ("q", "t", "anchor"):
                if np.any(x[k] <= 0) or not np.allclose(x[k].sum(-1), 1, rtol=0, atol=1e-8):
                    raise ValueError(f"Invalid probabilities in {k}")
        else:
            z = rng.normal(size=(5, 4))
            x = dict(x=rng.normal(size=(5, model.width)), z=z, q=sm(z), t=sm(0.8 * z),
                     anchor=np.stack([sm(z + rng.normal(size=z.shape) * 0.1) for _ in SEEDS]))
        out = engine.select(x, model, ("a", "b_free", "b_winner", "b_strict", "c"))
        if args.output:
            with args.output.open("xb") as stream:
                np.savez_compressed(stream, **out)
        if args.model:
            print(stem, "input width", model.width, "output shape", out["a"].shape)
        count += 1
    print(f"Verified {count} models across {len(SEEDS)} seeds")


if __name__ == "__main__":
    main()
