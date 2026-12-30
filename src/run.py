"""Refit and score RDT policies by training prefix."""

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
    """Group stages by model. Stage P supplies the history for cumulative margins."""
    by_name = {}
    for stage in stages:
        for f in paths(stage):
            by_name.setdefault(f.name, []).append(f)
    for group in by_name.values():
        yield sorted(group, key=lambda f: f.parent.name != "P")


def _pool(files, cumulative):
    # Keep evaluation labels separate before concatenating the feature blocks.
    data = read_input(files[0], metadata=False, history=cumulative)
    data["stem"] = files[0].stem
    labels = [data["y"][TEST].copy()]
    data["y"] = data["y"][:PREFIX].copy()
    if len(files) > 1:
        extra = [read_input(f, metadata=False, history=False, evaluation_only=True) for f in files[1:]]
        labels.extend(other.pop("y") for other in extra)
        for k in ("x", "z", "q", "t", "anchor"):
            data[k] = np.concatenate([data[k]] + [other[k] for other in extra], axis=int(k == "anchor"))
    return data, labels


def _predict_group(files, outputs=None, *, shared=None, raw_refit=False, audit_free=None):
    names = requested(files[0].parent.name, outputs)
    cumulative = EXTRA in names
    need_a = "a" in names or cumulative
    need_c = "c" in names or cumulative
    b_modes = [m for m in b.MODES if "b_" + m in names or (m == "strict" and cumulative)]
    data, labels = _pool(files, cumulative)
    if need_a:
        flow = load_pack(data["stem"])["flow"]
    # With all v0.1a blends at zero, prediction returns the anchors directly.
    features = prepare(data) if (b_modes or need_c or (need_a and flow[:, 1].any())) else None
    if b_modes or need_c:
        channels, mix_weights = experts(data, features, shared=shared)
    if "free" in b_modes:
        # All seeds share the free mixture. Keep the unadjusted result for
        # the historical byte test, including any solver roundoff.
        raw = channels["mix"][TEST]
        free = raw if raw_refit else b.replay_free(channels, mix_weights, data["stem"])
        if audit_free is not None:
            audit_free(raw, free)
    if need_c:
        expert_probs = np.stack([channels[channel] for channel in CHANNELS], 1)
    for seed_idx, seed in enumerate(SEEDS):
        p = data["anchor"][seed_idx]
        out = {}
        margin_floor = None
        if need_a:
            a_probs = a.predict(
                data, seed_idx, flow[seed_idx], features, slice(None) if cumulative else TEST
            )
            if "a" in names:
                out["a"] = a_probs[TEST] if cumulative else a_probs
        if b_modes:
            b_outputs = b.predict(
                p, channels, data["y"], b_modes, evaluation_only=True, keep_strict=cumulative
            )
            if "free" in b_outputs:
                b_outputs["free"] = free
            for name, z in b_outputs.items():
                if "b_" + name in names:
                    out["b_" + name] = z[TEST] if cumulative and name == "strict" else z
        if "c" in names:
            theta = c.select_pair(p[VALID], expert_probs[VALID], mix_weights, data["y"][VALID])
            out["c"] = c.apply(p[TEST], expert_probs[TEST], mix_weights, theta)
        if cumulative:
            end = PREFIX + len(labels[0])
            margin_floor = envelope(
                p[:end], a_probs[:end], b_outputs["strict"][:end], data, seed_idx
            )
            out[EXTRA] = c.cumulative(
                p[:end], sm(-margin_floor), expert_probs[:end], mix_weights, data["y"]
            )
        offset = 0
        for f, y in zip(files, labels, strict=True):
            stop = offset + len(y)
            block = {
                name: out[name][offset:stop] for name in names if name != EXTRA or f.parent.name == "P"
            }
            check(
                p[PREFIX + offset : PREFIX + stop], block, margin_floor[TEST] if EXTRA in block else None
            )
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
