"""Load one model per training prefix and score each stage with the C++ backend."""

from functools import lru_cache, partial
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.validation import compare, summarize, requested
from common.execution import map_groups
from src.frozen import Frozen
from src.run import groups


@lru_cache(maxsize=1)
def _load(library):
    return Frozen(library)


def _score(library, outputs, files):
    return list(summarize(_load(library).predict_group(files, outputs), outputs))


if __name__ == "__main__":
    stages = sys.argv[2:] or ["P"]
    outputs = None
    if "RDT_OUTPUTS" in os.environ:
        outputs = tuple(os.environ["RDT_OUTPUTS"].split(","))
        for stage in stages:
            requested(stage, outputs)
    fn = partial(_score, Path(sys.argv[1]).resolve(), outputs)
    results = map_groups(fn, groups(stages), frozen=True)
    compare(stages, (row for batch in results for row in batch), outputs)
