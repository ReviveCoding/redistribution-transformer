"""Read training prefixes, evaluation blocks and per-task labels from the RDT archive."""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "common"
TRAIN, PREFIX, SEEDS = 300, 600, (201, 202, 203)
VALID = slice(TRAIN, PREFIX)
TEST = slice(PREFIX, None)
STAGES = tuple("HIJKLMNOP")
HISTORY = ("p24", "p23", "p22")


def paths(stage):
    if stage not in STAGES:
        raise ValueError(stage)
    files = sorted((ROOT / "inputs" / stage).glob("*.npz"))
    if len(files) != 12:
        raise ValueError(f"missing input for {stage}")
    return files


def _load(path, keys=None):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in (f.files if keys is None else keys)}


def _bits(x):
    if x.dtype != np.dtype("<f8"):
        raise TypeError(x.dtype)
    return x.view("<u8")


def encode_anchor(x):
    return _bits(x[0]), np.bitwise_xor(_bits(x[1:]), _bits(x[0]))


def decode_anchor(data):
    ref = data.pop("anchor0")
    delta = data.pop("seed_delta")
    out = np.empty((1 + len(delta), *ref.shape), dtype="<u8")
    out[0] = ref
    np.bitwise_xor(delta, ref, out=out[1:])
    return out.view("<f8")


def split_input(f, raw):
    """Write the shared prefix once and reject any subsequent byte mismatch."""
    f = Path(f)

    def write(dst, values):
        if dst.is_file():
            old = _load(dst)
            if old.keys() != values.keys() or any(
                old[k].dtype != x.dtype or old[k].shape != x.shape or old[k].tobytes() != x.tobytes()
                for k, x in values.items()
            ):
                raise ValueError(f"incompatible shared data at {dst}")
        else:
            np.savez_compressed(dst, **values)

    label_path = HOME / "labels" / (f.parent.name + "_" + f.stem.rsplit("_", 1)[0] + ".npz")
    labels = {k: raw[k][TEST] for k in ("y", "id")}
    labels.update({k: raw[k] for k in ("group", "fresh") if k in raw})
    write(label_path, labels)
    x = raw["x"].astype("<f4")
    if x.astype(raw["x"].dtype).tobytes() != raw["x"].tobytes():
        raise ValueError("lossy feature cast")
    train = {k: raw[k][:PREFIX] for k in ("z", "q", "t", "y", "id")}
    test = {k: raw[k][TEST] for k in ("z", "q", "t")}
    train["x"] = x[:PREFIX]
    test["x"] = x[TEST]
    test["x_type"] = raw["x"].dtype.str.encode()
    for data, rows in ((train, slice(PREFIX)), (test, TEST)):
        data["anchor0"], data["seed_delta"] = encode_anchor(raw["anchor"][:, rows])
    write(HOME / "prefix" / f.name, train)
    # XOR preserves the exact bits of each historical probability.
    if f.parent.name == "P":
        previous = raw["anchor"]
        for k in HISTORY:
            delta = np.bitwise_xor(_bits(raw[k]), _bits(previous))
            if delta.any():
                test[k] = delta
            previous = raw[k]
    np.savez_compressed(f, **test)


_KEYS = ("x", "z", "q", "t", "anchor0", "seed_delta")


def _prefix(f, metadata):
    keys = _KEYS + (("y", "id") if metadata else ("y",))
    prefix = _load(HOME / "prefix" / f.name, keys)
    prefix["anchor"] = decode_anchor(prefix)
    return prefix


def _history(d, data, rows, copy_aliases):
    previous = d["anchor"]
    for k in HISTORY:
        if k in data.files:
            delta = data[k][:, rows]
            previous = np.bitwise_xor(_bits(previous), delta).view("<f8")
        elif copy_aliases:
            previous = previous.copy()
        d[k] = previous


def read_training(f):
    """Load the 600 training and validation rows, including margin history for Stage P."""
    f = Path(f)
    d = _prefix(f, False)
    if f.parent.name == "P":
        with np.load(f, allow_pickle=False) as data:
            _history(d, data, slice(PREFIX), False)
    d["stem"] = f.stem
    return d


def read_input(f, *, metadata=True, history=True, evaluation_only=False):
    """Reconstruct arrays in archive order. The caller splits off the evaluation labels."""
    f = Path(f)
    task = f.stem.rsplit("_", 1)[0]
    label_path = HOME / "labels" / (f.parent.name + "_" + task + ".npz")
    labels = _load(label_path, None if metadata else ("y",))
    with np.load(f, allow_pickle=False) as data:
        d = {k: data[k] for k in _KEYS}
        dtype = bytes(data["x_type"]).decode()
        d["anchor"] = decode_anchor(d)
        d.update(labels)
        if not evaluation_only:
            prefix = _prefix(f, metadata)
            for k, a in prefix.items():
                d[k] = np.concatenate((a, d[k]), axis=int(k == "anchor"))
            del prefix
        d["x"] = d["x"].astype(dtype, copy=False)
        if f.parent.name == "P" and history:
            _history(d, data, TEST if evaluation_only else slice(None), metadata)
    return d
