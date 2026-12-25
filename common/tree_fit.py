"""Fit and cache the five CatBoost models for each training prefix."""

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import os
import platform
from zipfile import ZipFile, BadZipFile

import numpy as np
import catboost
from catboost import CatBoostClassifier, CatBoostError, Pool
from .cache import directory, digest, intact, locked, publish
from .math_ops import lp

PARAMETERS = dict(
    depth=4,
    learning_rate=0.075,
    l2_leaf_reg=3,
    allow_writing_files=False,
    thread_count=1,
    verbose=False,
)
KINDS = ("Tree", "Offset", "Ordinal0", "Ordinal1", "Ordinal2")


class SingleThreadClassifier(CatBoostClassifier):
    def get_feature_importance(self, *args, **kwargs):
        # CatBoost 1.2.10 defaults to all cores for the post-fit importance pass,
        # independently of the thread count used for training.
        if len(args) < 4:
            kwargs.setdefault("thread_count", 1)
        return super().get_feature_importance(*args, **kwargs)


def _fit(x, y, seed, baseline):
    result = []
    for kind in KINDS:
        ordinal = kind.startswith("Ordinal")
        labels = (y > int(kind[-1])).astype(int) if ordinal else y
        pool = Pool(x, label=labels, baseline=baseline if kind == "Offset" else None, thread_count=1)
        rounds = 65 if kind == "Offset" else 130
        # Fixed-length fits only need the metric at the last iteration.
        model = SingleThreadClassifier(
            **PARAMETERS,
            iterations=rounds,
            metric_period=rounds,
            loss_function="Logloss" if ordinal else "MultiClass",
            random_seed=seed,
        )
        model.fit(pool)
        result.append(model)
    return result


def model_key(x, y, seed, baseline):
    hasher = hashlib.sha256()
    hasher.update(
        repr(
            (
                seed,
                PARAMETERS,
                KINDS,
                catboost.__version__,
                np.__version__,
                platform.machine(),
                platform.system(),
                digest(Path(__file__)),
            )
        ).encode()
    )
    for a in (x, y, baseline):
        hasher.update(repr((a.shape, a.dtype.str)).encode())
        hasher.update(a.tobytes(order="C"))
    return hasher.hexdigest()


def _read(path, temp):
    models = []
    with ZipFile(path) as archive:
        for kind in KINDS:
            # Read the named model into a local file with a fixed path.
            temp.write_bytes(archive.read(kind))
            model = SingleThreadClassifier()
            model.load_model(str(temp), format="cbm")
            if model.tree_count_ != (65 if kind == "Offset" else 130):
                raise ValueError("incomplete cached forest")
            models.append(model)
    return models


def fitted(x, y, seed, t, stats):
    """Fit on 300 or 600 rows. RDT_EXPERT_CACHE=1 enables reuse across runs."""
    if len(x) != len(y) or len(y) != len(t):
        raise ValueError("inconsistent training rows")
    baseline = lp(t)
    if os.environ.get("RDT_EXPERT_CACHE") != "1":
        stats["fits"] += len(KINDS)
        return _fit(x, y, seed, baseline)
    key = model_key(x, y, seed, baseline)
    folder = directory("experts")
    path = folder / (key + ".zip")
    with locked(path), TemporaryDirectory(dir=folder) as tmp:
        temp = Path(tmp) / "tree.cbm"
        if intact(path, key):
            try:
                models = _read(path, temp)
            except (BadZipFile, CatBoostError, ValueError, KeyError, EOFError):
                pass
            else:
                stats["hits"] += len(models)
                return models
        models = _fit(x, y, seed, baseline)
        stats["fits"] += len(models)
        staged = Path(tmp) / "expert.zip"
        with ZipFile(staged, "w") as archive:
            for kind, model in zip(KINDS, models, strict=True):
                model.save_model(str(temp), format="cbm")
                archive.write(temp, kind)
        publish(staged, path, key)
        return models
