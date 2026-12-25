"""Regression tests for output selection, cache reuse and worker limits."""

from itertools import combinations
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from common.cache import build_key, FLAGS
from common.data import paths, read_input, PREFIX, TRAIN, HISTORY
from common.execution import dispatch_plan, worker_count
from common.experts import SharedTrees, trees
from common.math_ops import lp
from common.models import load_pack
from common.validation import EXTRA, requested
from .c import PAIR_KEYS
from .frozen import Frozen


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def check_outputs(lib):
    model = Frozen(lib)
    f = paths("P")[0]
    d = read_input(f, metadata=False, evaluation_only=True)
    # Use one complete tile and one extra row, excluding labels from inference.
    d = {k: (v[:, :33] if k in ("anchor", *HISTORY) else v[:33]) for k, v in d.items() if k != "y"}
    names = requested("P", None)
    pack = load_pack(f.stem, full=True)
    for inactive in (False, True):
        if inactive:
            # Zero blends still require the cumulative floor and numerical guard.
            pack["flow"][:, 1] = 0.0
            pack["strict"][:] = 0.0
            pack["theta"][:] = PAIR_KEYS[0]
            pack["cumulative"][:] = PAIR_KEYS[0]
        prepared = model.prepare(pack)
        full = model.select(d, prepared, names)
        for size in range(1, len(names) + 1):
            for group in combinations(names, size):
                subset = model.select(d, prepared, group)
                require(tuple(subset) == group, "unexpected output")
                for name in group:
                    np.testing.assert_array_equal(full[name], subset[name])
    for name in ("x", "z", "q", "t", "anchor"):
        for value in (np.inf, np.nan):
            corrupt = d[name].copy()
            corrupt.flat[-1] = value
            with np.testing.assert_raises(ValueError):
                model.select(dict(d, **{name: corrupt}), prepared, "c")
    for name in ("q", "t", "anchor"):
        with np.testing.assert_raises(ValueError):
            model.evaluate(dict(d, **{name: d[name] * 0.5}), prepared)
    with np.testing.assert_raises(ValueError):
        model.select(d, prepared, ())
    with np.testing.assert_raises(ValueError):
        model.select(d, prepared, ("unknown",))
    with np.testing.assert_raises(ValueError):
        model.prepare(dict(pack, cumulative=np.full((3, 5), np.nan)))
    with np.testing.assert_raises(ValueError):
        model.select(d, model.prepare({k: v for k, v in pack.items() if k != "cumulative"}), EXTRA)
    print("126 selector combinations, inactive policies and bad inputs verified")


def check_cache():
    from common import tree_fit

    f = paths("P")[0]
    d = read_input(f, metadata=False, history=False)
    x, t, y = d["x"], d["t"], d["y"][:PREFIX]
    seed = int(f.stem[-4:])
    stats = {"fits": 0, "hits": 0}
    with TemporaryDirectory() as tmp, patch.dict(os.environ, RDT_CACHE_DIR=tmp, RDT_EXPERT_CACHE="1"):
        args = (x[:PREFIX], y, seed, t[:PREFIX])
        initial = trees(*args, stats=stats)
        warm = trees(*args, stats=stats)
        require(stats == {"fits": 5, "hits": 5}, "unexpected training/cache counts")
        (archive,) = Path(tmp, "experts").glob("*.zip")
        archive.write_bytes(b"incomplete")
        rebuilt = trees(*args, stats=stats)
        require(stats == {"fits": 10, "hits": 5}, "corrupted cache was not repaired")
        for key in initial:
            np.testing.assert_array_equal(initial[key], warm[key])
            np.testing.assert_array_equal(initial[key], rebuilt[key])
        train_x, train_y, baseline = x[:TRAIN], y[:TRAIN], lp(t[:TRAIN])
        original = tree_fit.model_key(train_x, train_y, seed, baseline)
        for values in (
            (train_x + 1, train_y, seed, baseline),
            (train_x, (train_y + 1) % 4, seed, baseline),
            (train_x, train_y, seed + 1, baseline),
            (train_x, train_y, seed, baseline + 1),
        ):
            require(tree_fit.model_key(*values) != original, "stale training key")
        with patch.dict(tree_fit.PARAMETERS, depth=5):
            require(
                tree_fit.model_key(train_x, train_y, seed, baseline) != original,
                "settings missing from key",
            )
        shared = SharedTrees()
        shared.predict(x, y, seed, t, None)
        with np.testing.assert_raises(ValueError):
            shared.predict(x[:PREFIX], y, seed + 1, t[:PREFIX], None)
        with np.testing.assert_raises(ValueError):
            shared.predict(x[:PREFIX], (y + 1) % 4, seed, t[:PREFIX], None)
        if compiler := shutil.which("g++"):
            root = Path(tmp)
            (root / "native").mkdir()
            (root / "common/native").mkdir(parents=True)
            header = root / "common/native/test.hpp"
            header.write_text("A")
            key = build_key(compiler, root=root)
            require(build_key(compiler, root=root) == key, "unstable build key")
            require(build_key(compiler, FLAGS + ("-g",), root) != key, "missing flag dependency")
            header.write_text("B")
            require(build_key(compiler, root=root) != key, "missing header dependency")
    print("expert cache hit, invalidation, corruption and prefix isolation verified")


def check_runtime(library=None):
    for (jobs, groups, cpus, available, cost, budget), expected in (
        (("auto", 72, 8, 4000, 256, 512), 2),
        (("auto", 72, 8, 4000, 64, 512), 8),
        (("4", 72, 8, 300, 256, None), 1),
        (("8", 2, 8, 8000, 256, None), 2),
        (("auto", 72, 8, None, 256, None), 1),
    ):
        require(worker_count(jobs, groups, cpus, available, cost, budget) == expected, "worker limit")
    for jobs, budget, frozen, expected in (
        ("auto", 112, True, ("threads", 4)),
        ("auto", 112, False, ("serial", 1)),
        ("auto", 512, False, ("processes", 2)),
        ("auto", 512, True, ("processes", 8)),
        ("4", 155, True, ("processes", 2)),
    ):
        require(dispatch_plan(jobs, 72, 8, 4000, budget, frozen) == expected, "wrong backend")
    check_cache()
    if library:
        check_outputs(library)
