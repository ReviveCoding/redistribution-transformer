"""ctypes interface to the optional C++ policy scorer."""

import ctypes as ct
from functools import lru_cache
import os
import numpy as np
from .data import TRAIN


@lru_cache(maxsize=1)
def _scorer(path):
    function = ct.CDLL(path).score_pairs
    function.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 8
    function.restype = ct.c_int
    return function


def pair_scores(p, E, prior, blends, rates, y, ceiling):
    path = os.environ.get("RDT_KERNELS")
    if not path:
        return None
    if (
        np.shape(p) != (TRAIN, 4)
        or np.shape(E) != (TRAIN, 6, 4)
        or np.shape(y) != (TRAIN,)
        or (ceiling is not None and np.shape(ceiling) != (TRAIN, 4))
        or np.asarray(y).dtype.kind not in "iu"
        or np.min(y) < 0
        or np.max(y) > 3
    ):
        raise ValueError("invalid paired validation input")
    args = [
        np.require(a, dtype=np.float64, requirements=("C", "A")) for a in (p, E, prior, blends, rates)
    ]
    labels = np.require(y, dtype=np.int32, requirements=("C", "A"))
    bounds = None if ceiling is None else np.require(ceiling, dtype=np.float64, requirements=("C", "A"))
    if args[2].shape != (len(prior), 8) or args[3].ndim != 1 or args[4].ndim != 1:
        raise ValueError("invalid candidate grid")
    probabilities = np.empty((1 + len(prior) * len(blends) * len(rates), TRAIN))
    status = _scorer(path)(
        TRAIN,
        len(prior),
        len(blends),
        len(rates),
        *(a.ctypes.data for a in args),
        labels.ctypes.data,
        None if bounds is None else bounds.ctypes.data,
        probabilities.ctypes.data,
    )
    if status or not np.isfinite(probabilities).all() or probabilities.min() <= 0:
        raise ArithmeticError("invalid candidate probability")
    return probabilities
