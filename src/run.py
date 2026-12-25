"""RDT v0.1. Evaluation labels never enter fitting or policy selection."""

import sys
from pathlib import Path
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.data import ROOT as ROOT, read_input, VALID, PREFIX, TEST, SEEDS, STAGES, paths
from common.experts import CHANNELS, experts
from common.math_ops import prepare, sm
from common.models import load_pack
from common.validation import check, requested, EXTRA, envelope, summarize, compare
from common.execution import map_groups
from src import a, b, c


def groups(stages):
    """Files having the same stem reference the exact same prefix and model."""
    by_name = {}
    for stage in stages:
        for f in paths(stage):
            by_name.setdefault(f.name, []).append(f)
    for group in by_name.values():
        yield sorted(group, key=lambda f: f.parent.name != "P")


def _pool(files, cumulative):
    # P comes first if present. Only P needs the three historical margins.
    d = read_input(files[0], metadata=False, history=cumulative)
    d["stem"] = files[0].stem
    truth = [d["y"][TEST].copy()]
    d["y"] = d["y"][:PREFIX].copy()
    if len(files) > 1:
        extra = [read_input(f, metadata=False, history=False, evaluation_only=True) for f in files[1:]]
        truth.extend(other.pop("y") for other in extra)
        for k in ("x", "z", "q", "t", "anchor"):
            d[k] = np.concatenate([d[k]] + [other[k] for other in extra], axis=int(k == "anchor"))
    return d, truth


def _predict_group(files, outputs=None, *, shared=None):
    names = requested(files[0].parent.name, outputs)
    cumulative = EXTRA in names
    need_a = "a" in names or cumulative
    need_c = "c" in names or cumulative
    middle_modes = [m for m in b.MODES if "b_" + m in names or (m == "strict" and cumulative)]
    d, truth = _pool(files, cumulative)
    if need_a:
        weights = load_pack(d["stem"])["flow"]
    # A completely inactive a-only request needs no feature basis.
    features = prepare(d) if (middle_modes or need_c or (need_a and weights[:, 1].any())) else None
    if middle_modes or need_c:
        h, w = experts(d, features, shared=shared)
    if need_c:
        E = np.stack([h[q] for q in CHANNELS], 1)
    for k, seed in enumerate(SEEDS):
        p = d["anchor"][k]
        out = {}
        low = None
        if need_a:
            first = a.predict(d, k, weights[k], features, slice(None) if cumulative else TEST)
            if "a" in names:
                out["a"] = first[TEST] if cumulative else first
        if middle_modes:
            middle = b.predict(p, h, d["y"], middle_modes, evaluation_only=True, keep_strict=cumulative)
            for name, z in middle.items():
                if "b_" + name in names:
                    out["b_" + name] = z[TEST] if cumulative and name == "strict" else z
        if "c" in names:
            theta = c.select_pair(p[VALID], E[VALID], w, d["y"][VALID])
            out["c"] = c.apply(p[TEST], E[TEST], w, theta)
        if cumulative:
            end = PREFIX + len(truth[0])
            low = envelope(p[:end], first[:end], middle["strict"][:end], d, k)
            out[EXTRA] = c.cumulative(p[:end], sm(-low), E[:end], w, d["y"])
        offset = 0
        for f, y in zip(files, truth, strict=True):
            stop = offset + len(y)
            block = {
                name: out[name][offset:stop] for name in names if name != EXTRA or f.parent.name == "P"
            }
            check(p[PREFIX + offset : PREFIX + stop], block, low[TEST] if EXTRA in block else None)
            yield f, seed, block, y
            offset = stop


def predict(f, stage, outputs=None):
    f = Path(f)
    if f.parent.name != stage or stage not in STAGES:
        raise ValueError("unexpected stage")
    for _, seed, out, y in _predict_group([f], outputs):
        yield seed, out, y


def predict_all(stages=STAGES):
    for files in groups(stages):
        yield from _predict_group(files)


def _score_group(files):
    return list(summarize(_predict_group(files)))


def verify(*stages):
    results = map_groups(_score_group, groups(stages))
    compare(stages, (row for batch in results for row in batch))


if __name__ == "__main__":
    verify(*(sys.argv[1:] or ["P"]))
