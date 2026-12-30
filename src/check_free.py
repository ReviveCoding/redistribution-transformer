"""Synthetic regressions for the free mixture, including standalone C++ calls."""

import ctypes as ct
from unittest.mock import patch

import numpy as np

from common.data import PREFIX
from common.experts import CHANNELS
from . import b, c
from .frozen import BITS, INPUTS, Frozen


def check_free(library):
    # The first row rounds to an exact four-way tie only if the last two
    # products are grouped. The second has a real one-ulp lead in column 3.
    t = np.array([[.10, .15, .30, .45], [.08, .10, .10, .72]])
    x, z = np.zeros((2, 1)), np.zeros_like(t)
    anchor = np.stack([t] * 3)
    data = dict(x=x, z=z, q=t, t=t, anchor=anchor)
    saved = np.array([0., 0., 0., 2.**-54, 2.**-56, 1.])
    pack = dict(flow=np.zeros((3, 130)), params=np.zeros(129), mix=saved,
                theta=np.array([c.PAIR_KEYS[0]] * 3), strict=np.zeros(3))
    engine = Frozen(library)
    model = engine.prepare(pack)
    inputs = tuple(data[name] for name in INPUTS)
    selected, channels, status = engine._call(inputs, model, BITS["b_free"], True)
    expected = np.full_like(t, .25)
    expected[1, 3] = np.nextafter(.25, 1.)
    if status != 0:
        raise AssertionError("native tie resolution requested a Python fallback")
    np.testing.assert_array_equal(selected, np.stack([expected] * 3))

    # Exercise both older C entry points directly. Neither has a Python fallback.
    ptr = ct.c_void_p
    batch = engine.library.run_rows
    batch.argtypes = [ct.c_int] * 3 + [ptr] * 12
    batch.restype = ct.c_int
    output = np.empty((3, 2, 24))
    if batch(2, 1, 3, *(a.ctypes.data for a in inputs), *model.pointers, output.ctypes.data, None):
        raise AssertionError("run_rows failed")
    np.testing.assert_array_equal(output[:, :, 4:8], selected)
    scalar = engine.library.run_abc
    scalar.argtypes = [ptr, ct.c_int] + [ptr] * 7
    scalar.restype = ct.c_int
    for i in range(len(t)):
        features = np.r_[np.zeros(128), z[i], t[i], t[i]]
        out = np.empty(20)
        if scalar(x[i].ctypes.data, 1, features.ctypes.data, t[i].ctypes.data,
                  *model.pointers[:4], out.ctypes.data):
            raise AssertionError("run_abc failed")
        np.testing.assert_array_equal(out[4:8], expected[i])

    # A different optimizer residue can flip the first row. Preserve the raw
    # fit for auditing, and refuse to reconcile a different calibration.
    fit = np.array([2.**-51, 0., 0., 0., 0., 1. - 2.**-51])
    padded = np.pad(channels, ((PREFIX, 0), (0, 0), (0, 0)))
    h = {name: padded[:, j] for j, name in enumerate(CHANNELS)}
    h["mix"] = np.ascontiguousarray(padded.transpose(0, 2, 1)) @ fit
    raw = h["mix"].copy()
    if raw[PREFIX].argmax() == expected[0].argmax():
        raise AssertionError("fixture does not reproduce a winner flip")
    with patch.object(b, "load_pack", return_value={"mix": saved}):
        np.testing.assert_array_equal(b.replay_free(h, fit, "test"), expected)
    np.testing.assert_array_equal(h["mix"], raw)
    with patch.object(b, "load_pack", return_value={"mix": np.full(6, 1. / 6)}):
        with np.testing.assert_raises(ArithmeticError):
            b.replay_free(h, fit, "test")
    print("Native scalar, batch, selected and refit tie checks passed.")
