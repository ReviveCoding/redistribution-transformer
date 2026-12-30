"""Compare the C-order bytes of each probability array with the archived digests."""

import csv
from functools import lru_cache
import hashlib
import os
import platform

from common.data import ROOT, STAGES
from common.execution import map_groups
from common.validation import summarize, compare
from .run import groups, _predict_group
from .frozen import Frozen

REFERENCE = ROOT / "results" / "efficiency" / "runtime_reference.csv"


@lru_cache(maxsize=1)
def _engine(path):
    return Frozen(path)


def _record(items):
    hashes = {}

    def collect():
        for f, seed, values, y in items:
            for key, probabilities in values.items():
                record_key = f"{f.parent.name}/{f.stem}/{seed}/{key}"
                hashes[record_key] = (
                    len(probabilities), hashlib.sha256(probabilities.tobytes(order="C")).hexdigest()
                )
            yield f, seed, values, y

    return list(summarize(collect())), hashes


def _group(files):
    results = {"refit": _record(_predict_group(files, raw_refit=True))}
    if path := os.environ.get("RDT_KERNELS"):
        results["frozen"] = _record(_engine(path).predict_group(files))
    return results


def main():
    with REFERENCE.open(newline="") as stream:
        references = {(row["path"], row["stage"]): row for row in csv.DictReader(stream)}
    blocks = list(map_groups(_group, groups(STAGES)))
    failures = []
    for method in ("refit", "frozen") if os.environ.get("RDT_KERNELS") else ("refit",):
        compare(STAGES, (row for batch in blocks for row in batch[method][0]))
        arrays = {k: v for block in blocks for k, v in block[method][1].items()}
        mismatched = []
        for stage in STAGES:
            target = references[method, stage]
            selected = sorted(k for k in arrays if k.startswith(stage + "/"))
            total = sum(arrays[k][0] for k in selected)
            payload = "".join(f"{k} {arrays[k][0]} {arrays[k][1]}\n" for k in selected)
            if (
                len(selected) != int(target["arrays"])
                or total != int(target["vectors"])
                or hashlib.sha256(payload.encode()).hexdigest() != target["sha256"]
            ):
                mismatched.append(stage)
        if mismatched:
            failures.append(f"{method} stages {','.join(mismatched)}")
        else:
            print(method, len(arrays), "arrays", sum(v[0] for v in arrays.values()), "vectors, exact match")
    if failures:
        core = os.environ.get("OPENBLAS_CORETYPE", "auto")
        disabled = os.environ.get("NPY_DISABLE_CPU_FEATURES", "none")
        raise ArithmeticError(
            f"{' and '.join(failures)} differ from the exact reference. "
            f"Python {platform.python_version()}, {' '.join(platform.libc_ver())}, "
            f"OpenBLAS core={core}, disabled NumPy features={disabled}. "
            "See docs/Archive.md for the reference runtime. No tolerance applies to these hashes."
        )


if __name__ == "__main__":
    main()
