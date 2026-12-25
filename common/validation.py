"""Check probability constraints and compare per-seed NLL with the archive."""

import csv
import numpy as np
from .data import ROOT, paths
from .math_ops import margin

MODES = ("a", "b_winner", "b_free", "b_strict", "c")
EXTRA = "c_cumulative"


def requested(stage, outputs):
    available = MODES + ((EXTRA,) if stage == "P" else ())
    if outputs is None:
        return available
    if isinstance(outputs, str):
        outputs = (outputs,)
    outputs = tuple(outputs)
    if not outputs or set(outputs) - set(available):
        raise ValueError(f"expected a subset of {available}")
    return tuple(dict.fromkeys(outputs))


def envelope(p, first, strict, d, k):
    floor = margin(p)
    for x in (first, strict, d["p22"][k], d["p23"][k], d["p24"][k]):
        np.maximum(floor, margin(x), out=floor)
    return floor


def check(p, out, low=None):
    ref = margin(p)
    for name, z in out.items():
        if z.shape != p.shape or not (z.min() > 0 and abs(z.sum(1) - 1).max() < 1e-9):
            raise ArithmeticError(f"invalid probability for {name}")
        if name != "b_free" and not np.array_equal(z.argmax(1), p.argmax(1)):
            raise ArithmeticError(f"changed winner for {name}")
        if name not in ("b_free", "b_winner"):
            m = margin(z)
            if not ((m - ref).min() > -1.0e-8 and (m - ref).max() < np.log(4) + 1.0e-8):
                raise ArithmeticError(f"margin violation for {name}")
            if name == EXTRA and not (m - low).min() > -1.0e-8:
                raise ArithmeticError("cumulative margin violation")


def summarize(records, outputs=None):
    # Sending one loss per output keeps prediction arrays in the worker.
    for f, seed, out, y in records:
        stage = f.parent.name
        if set(out) != set(requested(stage, outputs)):
            raise ValueError("missing output")
        rows = np.arange(len(y))
        yield (stage, f.stem, seed), {key: float(-np.log(z[rows, y]).mean()) for key, z in out.items()}


def compare(stages, summary, outputs=None):
    with (ROOT / "results/expected.csv").open(newline="") as handle:
        table = {}
        for row in csv.DictReader(handle):
            if row["stage"] not in stages:
                continue
            key = (row["stage"], row["model"], int(row["seed"]))
            if key in table:
                raise ValueError(f"duplicate reference {key}")
            table[key] = row
    stats = {stage: [0, 0.0] for stage in stages}
    for run_key, losses in summary:
        saved = table.pop(run_key, None)
        if saved is None:
            raise ValueError(f"duplicate or extra result {run_key}")
        if set(losses) != set(requested(run_key[0], outputs)):
            raise ValueError(f"missing score in {run_key}")
        totals = stats[run_key[0]]
        for name, loss in losses.items():
            diff = abs(loss - float(saved[name]))
            if not diff < 1e-8:
                raise ArithmeticError((run_key, name, diff))
            totals[1] = max(totals[1], diff)
            totals[0] += 1
    if table:
        raise ValueError(f"missing results: {len(table)}")
    for stage, (count, err) in stats.items():
        if count != 36 * len(requested(stage, outputs)):
            raise ValueError(f"wrong count in {stage}")
        print(stage, count, "maxerr", err, flush=True)


def verify_records(stages, records):
    compare(stages, summarize(records))


def verify(stage, predictor):
    verify_records([stage], ((f, *row) for f in paths(stage) for row in predictor(f, stage)))
