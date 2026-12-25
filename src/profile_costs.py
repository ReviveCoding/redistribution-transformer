"""Measure exclusive elapsed time for one stage with the original refit protocol."""

import csv
from collections import Counter
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data import paths
from src import a, b, c, run


def measure(stage):
    times = Counter()

    def timed(name, fn):
        @wraps(fn)
        def call(*args, **kwargs):
            start = perf_counter()
            result = fn(*args, **kwargs)
            times[name] += perf_counter() - start
            return result

        return call

    parts = [
        (run, "read_input", "input"),
        (run, "load_pack", "flow_io"),
        (run, "prepare", "basis"),
        (run, "experts", "experts"),
        (a, "predict", "a"),
        (b, "predict", "b"),
        (c, "select_pair", "selection"),
        (c, "apply", "apply"),
        (run, "envelope", "envelope"),
        (run, "check", "validation"),
    ]
    with ExitStack() as ctx:
        for module, attr, name in parts:
            ctx.enter_context(patch.object(module, attr, timed(name, getattr(module, attr))))
        start = perf_counter()
        for f in paths(stage):
            for _ in run.predict(f, stage):
                pass
        total = perf_counter() - start
    # The cumulative call also uses select_pair and apply. Attribute these only once.
    times["c_both"] = times.pop("selection") + times.pop("apply") + times.pop("envelope", 0.0)
    times["other"] = total - sum(times.values())
    times["total"] = total
    return dict(times)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "P"
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    # Import the training backend outside of timed regions.
    from importlib import import_module

    import_module("catboost")
    import_module("scipy.optimize")
    for trial in range(1, trials + 1):
        result = measure(stage)
        if trial == 1:
            out = csv.DictWriter(sys.stdout, fieldnames=["stage", "trial", *result])
            out.writeheader()
        out.writerow(dict(stage=stage, trial=trial, **result))
