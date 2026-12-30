"""Compare NumPy refitting, the published interface and direct C++ inference."""

import ctypes as ct
from functools import lru_cache, partial
import os
import sys

import numpy as np

from common.data import SEEDS, STAGES, read_input
from common.execution import map_groups
from common.models import load_pack
from common.validation import EXTRA, check, compare, envelope, requested, summarize
from .frozen import Frozen, LAYOUT
from .run import _predict_group, groups


def native_outputs(engine, prepared, data, names):
    """Read the native blocks before any Python-side output processing."""
    raw, channels = engine.evaluate(data, prepared, cumulative=EXTRA in names)
    result = {
        key: raw[:, :, 4 * i : 4 * i + 4]
        for i, key in enumerate(LAYOUT) if key in names
    }
    if EXTRA in names:
        cumulative = engine.library.run_cumulative
        cumulative.argtypes = [ct.c_int] + [ct.c_void_p] * 10
        cumulative.restype = ct.c_int
        result[EXTRA] = np.empty_like(data["anchor"], dtype=np.float64, order="C")
        for k in range(len(SEEDS)):
            blocks = (data["anchor"][k], result["a"][k], result["b_strict"][k],
                      data["p22"][k], data["p23"][k], data["p24"][k])
            rows = len(blocks[0])
            if any(a.shape != (rows, 4) for a in blocks) or prepared.cumulative is None:
                raise ValueError("missing or incompatible cumulative history")
            buffers = [np.require(a, dtype=np.float64, requirements=("A", "C")) for a in blocks]
            buffers.extend((channels, prepared.arrays[2], prepared.cumulative[k], result[EXTRA][k]))
            status = cumulative(rows, *(a.ctypes.data for a in buffers))
            if status:
                raise ArithmeticError(f"native cumulative evaluation failed ({status})")
    return result


def agreement(x, y, context):
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ArithmeticError(f"{context}: invalid output")
    delta = float(np.max(np.abs(x - y)))
    changes = int(np.count_nonzero(x.argmax(-1) != y.argmax(-1)))
    if delta > 1e-10 or changes:
        raise ArithmeticError(f"{context}: max difference {delta}, winner changes {changes}")
    return delta


@lru_cache(maxsize=1)
def _engine(path):
    return Frozen(path)


def _group(library, require_raw, files):
    # Disable the optional C++ grid scorer on the Python side, also in spawned workers.
    if os.environ.get("RDT_KERNELS"):
        raise RuntimeError("NumPy comparison must run without the native scorer")
    engine = _engine(library)
    model = engine.prepare(load_pack(files[0].stem, full=True))
    resolved = 0

    def audit_free(raw, replay):
        nonlocal resolved
        if require_raw:
            np.testing.assert_array_equal(raw, replay, err_msg=files[0].stem)
        resolved = int(np.count_nonzero(raw.argmax(1) != replay.argmax(1)))

    # Refitting yields seeds first. Inference visits files first.
    records = {}
    for f, seed, ref, truth in _predict_group(files, audit_free=audit_free):
        if (f, seed) in records:
            raise ValueError(f"duplicate refit for {f}, seed {seed}")
        records[f, seed] = ref, truth
    scores = [[], [], []]
    maxima = {}
    vectors = 0
    for f in files:
        names = requested(f.parent.name, None)
        data = read_input(f, evaluation_only=True, metadata=False, history=EXTRA in names)
        y = data.pop("y")
        public = engine.select(data, model, names)
        native = native_outputs(engine, model, data, names)
        for name in names:
            single = engine.select(data, model, (name,))[name]
            np.testing.assert_array_equal(single, public[name])
        for k, seed in enumerate(SEEDS):
            ref, truth = records.pop((f, seed))
            if not np.array_equal(y, truth):
                raise ValueError(f"unaligned records for {f}, seed {seed}")
            paths = (ref, {n: public[n][k] for n in names}, {n: native[n][k] for n in names})
            for bucket, out in zip(scores, paths, strict=True):
                p = data["anchor"][k]
                floor = envelope(p, out["a"], out["b_strict"], data, k) if EXTRA in names else None
                check(p, out, floor)
                bucket.extend(summarize([(f, seed, out, y)]))
            for name in names:
                context = (f.parent.name, f.stem, seed, name)
                x, u, v = (r[name] for r in paths)
                maxima[name] = max(maxima.get(name, 0.), agreement(x, u, context),
                                   agreement(x, v, context), agreement(u, v, context))
                vectors += len(y)
    if records:
        raise ValueError("extra refit records")
    return scores, maxima, vectors, resolved


def main():
    if sys.argv[1:] not in ([], ["--require-raw"]):
        raise SystemExit("Usage: python -m src.parity [--require-raw]")
    library = os.environ.pop("RDT_KERNELS")
    worker = partial(_group, library, "--require-raw" in sys.argv)
    batches = list(map_groups(worker, groups(STAGES)))
    for i, name in enumerate(("NumPy refit", "Frozen.select", "C++")):
        print(name)
        compare(STAGES, (r for scores, _, _, _ in batches for r in scores[i]))
    vectors = sum(n for _, _, n, _ in batches)
    if len(batches) != 72 or vectors != 5_009_472:
        raise ValueError("incomplete parity check")
    for name in requested("P", None):
        print(name, "max absolute difference", max(m.get(name, 0.) for _, m, _, _ in batches))
    print("Refit ties with a change in raw winner, before repeating seeds:", sum(b[3] for b in batches))
    print(f"{len(batches)} models, {vectors} vectors, zero cross-backend winner differences")


if __name__ == "__main__":
    main()
