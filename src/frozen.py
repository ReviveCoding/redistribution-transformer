"""Fixed-parameter inference with checked model layout and a label-free numeric API."""

import ctypes as ct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from common.data import SEEDS, read_input
from common.math_ops import sm, margin
from common.models import load_pack
from common.validation import check, envelope, EXTRA, requested
from src import c


INPUTS = ("x", "z", "q", "t", "anchor")
LAYOUT = ("a", "b_free", "b_winner", "c", "guarded", "b_strict")
BITS = {name: 1 << i for i, name in enumerate(LAYOUT)}
FULL = sum(BITS.values())


def _double(a):
    return np.require(a, dtype=np.float64, requirements=("C", "A"))


def _readonly(a):
    # A prepared pack cannot be invalidated by later writes to the caller's arrays.
    return np.frombuffer(a.tobytes(), dtype=np.float64).reshape(a.shape)


@dataclass(frozen=True)
class _Prepared:
    width: int
    arrays: tuple
    cumulative: np.ndarray | None

    def __post_init__(self):
        object.__setattr__(self, "pointers", tuple(a.ctypes.data for a in self.arrays))

    def __reduce__(self):
        # A process-local pointer must never travel to another process.
        return type(self), (self.width, self.arrays, self.cumulative)


class Frozen:
    def __init__(self, library):
        self.library = ct.CDLL(str(library))
        self.selected = self.library.run_selected
        self.selected.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 12
        self.selected.restype = ct.c_int
        self.validate = self.library.validate_forest
        self.validate.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int]
        self.validate.restype = ct.c_int

    def prepare(self, pack):
        """Validate a model once. Reuse the returned pack for repeated calls."""
        arrays = tuple(_double(pack[k]) for k in ("flow", "params", "mix", "theta", "strict"))
        flow, params, mix, theta, strict = arrays
        seeds = len(SEEDS)
        if flow.ndim != 2:
            raise ValueError("expected a matrix of flow coefficients")
        n = (flow.shape[1] - 2 - 4 * 29) // 12
        if (
            not 1 <= n <= 1_000_000
            or flow.shape != (seeds, 2 + 4 * (3 * n + 29))
            or mix.shape != (6,)
            or theta.shape != (seeds, 5)
            or strict.shape != (seeds,)
            or params.ndim != 1
            or not all(np.isfinite(a).all() for a in arrays)
            or self.validate(params.ctypes.data, len(params), n)
        ):
            raise ValueError("invalid packed model layout or coefficients")
        if (
            mix.min() < 0
            or abs(mix.sum() - 1.0) > 1e-10
            or not np.isin(theta[:, 0], (0.0, 1.0)).all()
            or not np.isin(theta[:, 1], c.CAPS).all()
            or not np.isin(theta[:, 2], c.P).all()
            or not np.isin(theta[:, 3], c.B).all()
            or not np.isin(theta[:, 4], c.RATES).all()
            or not ((strict >= 0) & (strict <= 1)).all()
            or not ((flow[:, :2] >= 0) & (flow[:, :2] <= 1)).all()
        ):
            raise ValueError("invalid mixture or policy")
        extras = pack.get("cumulative")
        if extras is not None:
            extras = _double(extras)
            if extras.shape != (seeds, 5) or not all(tuple(row) in c.PAIR_KEYS for row in extras):
                raise ValueError("invalid cumulative policy")
            extras = _readonly(extras)
        return _Prepared(n, tuple(map(_readonly, arrays)), extras)

    def _call(self, inputs, model, mask, keep):
        rows, n = inputs[0].shape
        out = np.empty((3, rows, 4 * mask.bit_count()))
        channels = np.empty((rows, 6, 4)) if keep else None
        status = self.selected(
            rows,
            n,
            mask,
            *(a.ctypes.data for a in inputs),
            *model.pointers,
            out.ctypes.data,
            None if channels is None else channels.ctypes.data,
        )
        if status in (-1, -2):
            raise ValueError("invalid feature or probability input")
        if status not in (0, 1):
            raise ArithmeticError(f"native row evaluation failed ({status})")
        return out, channels, status

    def _evaluate(self, d, model, mask, keep):
        # Array owners stay live until C++ returns. C++ checks all numeric
        # invariants in the inference call, even for an inactive policy.
        inputs = tuple(np.ascontiguousarray(d[k], dtype=np.float64) for k in INPUTS)
        if not all(a.flags.aligned for a in inputs):
            inputs = tuple(_double(a) for a in inputs)
        rows, n = inputs[0].shape
        if (
            rows < 1
            or n != model.width
            or rows * max(n, 72) > 2147483647
            or any(a.shape != (rows, 4) for a in inputs[1:4])
            or inputs[4].shape != (3, rows, 4)
        ):
            raise ValueError("invalid feature shape")
        out, E, ambiguous = self._call(inputs, model, mask, keep)
        if ambiguous:
            # Restrict fallback to free rows where NumPy's summation
            # order can affect the winning index.
            i = 4 if mask & 1 else 0
            free = out[0, :, i : i + 4]
            close = (free.max(1, keepdims=True) - free <= 8 * np.finfo(float).eps).sum(1) > 1
            if E is not None:
                channels = E[close]
            else:
                subset = tuple(_double(a[close]) for a in inputs[:4]) + (_double(inputs[4][:, close]),)
                _, channels, _ = self._call(subset, model, BITS["b_free"], True)
            out[:, close, i : i + 4] = (
                np.ascontiguousarray(channels.transpose(0, 2, 1)) @ model.arrays[2]
            )
        return out, E

    def evaluate(self, d, pack, cumulative=False):
        """Original ABI. Six four-class blocks plus optional expert channels."""
        model = pack if isinstance(pack, _Prepared) else self.prepare(pack)
        return self._evaluate(d, model, FULL, cumulative)

    def select(self, d, pack, outputs):
        """Only requested study outputs, each [3, rows, 4]. No evaluation labels."""
        model = pack if isinstance(pack, _Prepared) else self.prepare(pack)
        names = requested("P" if model.cumulative is not None else "H", outputs)
        needed = set(names)
        cumulative = EXTRA in needed
        if cumulative:
            needed.update(("a", "b_strict"))
        if "c" in needed:
            needed.add("guarded")
        slots = [k for k in LAYOUT if k in needed]
        # The cumulative starting point remains mandatory, even if every
        # second-stage policy is inactive. In that case omit E entirely.
        keep = cumulative and bool(model.cumulative[:, 3].any())
        raw, E = self._evaluate(d, model, sum(BITS[name] for name in slots), keep)
        result = {name: raw[:, :, 4 * i : 4 * i + 4] for i, name in enumerate(slots)}
        if cumulative:
            result[EXTRA] = np.empty_like(result["a"])
        anchor = np.asarray(d["anchor"], dtype=np.float64)
        for k, p in enumerate(anchor):
            current = {name: values[k] for name, values in result.items()}
            low = None
            if cumulative:
                low = envelope(p, current["a"], current["b_strict"], d, k)
                current[EXTRA][:] = c.apply(
                    sm(-low), E, model.arrays[2], model.cumulative[k], margin(p) + np.log(4.0)
                )
            check(p, current, low)
        return {name: result[name] for name in names}

    def predict_group(self, files, outputs=None):
        model = self.prepare(load_pack(files[0].stem, full=True))
        for f in files:
            if f.stem != files[0].stem:
                raise ValueError("incorrect model group")
            for row in self._predict(f, f.parent.name, model, outputs):
                yield f, *row

    def predict(self, f, stage, outputs=None):
        f = Path(f)
        model = self.prepare(load_pack(f.stem, full=True))
        yield from self._predict(f, stage, model, outputs)

    def _predict(self, f, stage, model, outputs):
        if stage != f.parent.name:
            raise ValueError("stage mismatch")
        names = requested(stage, outputs)
        d = read_input(f, metadata=False, history=EXTRA in names, evaluation_only=True)
        truth = d.pop("y")
        predictions = self.select(d, model, names)
        for k, seed in enumerate(SEEDS):
            yield seed, {name: z[k] for name, z in predictions.items()}, truth
